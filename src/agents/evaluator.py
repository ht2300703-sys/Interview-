import json
import time
from dataclasses import dataclass, field
import requests

from src.agents.memory import InterviewMemory
from src.config import OLLAMA_BASE_URL, OLLAMA_MODEL

EVALUATOR_JSON_SYSTEM = """Bạn là Evaluator & Speech Coach Agent trong hệ thống phỏng vấn kỹ thuật IT.
Nhiệm vụ: Đánh giá ứng viên dựa trên transcript và chỉ số giọng nói (Speech Metrics), trả về DUY NHẤT một đối tượng JSON hợp lệ theo cấu trúc:
{
  "technical_accuracy": {"score": 7.5, "comment": "Nhận xét ngắn gọn tiếng Việt"},
  "technical_depth": {"score": 7.0, "comment": "Nhận xét ngắn gọn tiếng Việt"},
  "problem_solving": {"score": 7.5, "comment": "Nhận xét ngắn gọn tiếng Việt"},
  "communication_voice": {"score": 8.0, "comment": "Nhận xét tốc độ nói, khoảng lặng và từ đệm"},
  "strengths": ["Điểm mạnh 1", "Điểm mạnh 2"],
  "improvements": ["Điểm cần cải thiện 1", "Điểm cần cải thiện 2"],
  "recommendations": ["Khuyến nghị học tập 1", "Khuyến nghị học tập 2"]
}
Điểm số nằm trong khoảng 0.0 đến 10.0. KHÔNG giải thích ngoài JSON."""


@dataclass
class CriterionScore:
    name: str
    score: float
    comment: str


@dataclass
class EvaluationResult:
    technical_accuracy: CriterionScore
    technical_depth: CriterionScore
    problem_solving: CriterionScore
    communication_voice: CriterionScore
    overall_score: float
    strengths: list[str] = field(default_factory=list)
    improvements: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    avg_wpm: float = 0.0
    avg_pause_ratio: float = 0.0
    total_fillers: int = 0
    total_duration_sec: float = 0.0
    turn_count: int = 0
    latency_sec: float = 0.0
    used_fallback: bool = False


def _clamp_score(val, default: float = 6.5) -> float:
    try:
        s = float(val)
        return round(max(0.0, min(10.0, s)), 1)
    except (TypeError, ValueError):
        return default


def _parse_criterion(data: dict, key: str, label: str) -> CriterionScore:
    item = data.get(key)
    if isinstance(item, dict):
        return CriterionScore(
            name=label,
            score=_clamp_score(item.get("score")),
            comment=str(item.get("comment", "Đạt mức trung bình.")).strip() or "Đạt mức trung bình.",
        )
    return CriterionScore(name=label, score=_clamp_score(item), comment="Đạt mức trung bình.")


def _ensure_list(val, default: list[str]) -> list[str]:
    if isinstance(val, list):
        cleaned = [str(x).strip() for x in val if str(x).strip()]
        return cleaned or default
    if isinstance(val, str) and val.strip():
        return [val.strip()]
    return default


def _parse_json_dict(raw: str) -> dict:
    raw = (raw or "").strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = raw.find("{")
    if start == -1:
        raise ValueError("Không tìm thấy JSON.")
    depth = 0
    for i in range(start, len(raw)):
        if raw[i] == "{":
            depth += 1
        elif raw[i] == "}":
            depth -= 1
            if depth == 0:
                obj = json.loads(raw[start : i + 1])
                if isinstance(obj, dict):
                    return obj
                break
    raise ValueError("JSON đánh giá không hợp lệ.")


def evaluate_interview_structured(memory: InterviewMemory, temperature: float = 0.0) -> EvaluationResult:
    """Chấm điểm cuối buổi theo Rubric 4 tiêu chí có cấu trúc (JSON deterministic)."""
    t0 = time.perf_counter()
    turns = memory.turns
    if not turns:
        empty_c = CriterionScore("N/A", 0.0, "Chưa có dữ liệu.")
        return EvaluationResult(
            technical_accuracy=empty_c,
            technical_depth=empty_c,
            problem_solving=empty_c,
            communication_voice=empty_c,
            overall_score=0.0,
            used_fallback=True,
        )

    avg_wpm = round(sum(t.wpm for t in turns) / len(turns), 1)
    avg_pause = round(sum(t.pause_ratio for t in turns) / len(turns), 3)
    total_fillers = sum(t.filler_count for t in turns)
    total_dur = round(sum(t.duration_sec for t in turns), 1)

    transcript_lines = []
    for idx, t in enumerate(turns, 1):
        transcript_lines.append(
            f"Lượt {idx}:\n- Câu hỏi: {t.question}\n- Trả lời: {t.answer_corrected}\n"
            f"- Speech: {t.duration_sec}s, {t.wpm} WPM, khoảng lặng {t.pause_ratio*100:.1f}%, {t.filler_count} từ đệm"
        )

    user_prompt = (
        f"Vị trí phỏng vấn: {memory.role_topic}\n"
        f"Tổng hợp giọng nói: {len(turns)} lượt | Tổng thời lượng {total_dur}s | "
        f"Tốc độ TB {avg_wpm} WPM | Khoảng lặng TB {avg_pause*100:.1f}% | Tổng từ đệm {total_fillers}\n\n"
        f"=== TRANSCRIPT ===\n" + "\n\n".join(transcript_lines)
    )

    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "format": "json",
                "messages": [
                    {"role": "system", "content": EVALUATOR_JSON_SYSTEM},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "options": {"temperature": temperature, "num_predict": 600},
            },
            timeout=120,
        )
        resp.raise_for_status()
        data = _parse_json_dict(resp.json()["message"]["content"])

        c1 = _parse_criterion(data, "technical_accuracy", "Technical Accuracy (Độ chính xác kỹ thuật)")
        c2 = _parse_criterion(data, "technical_depth", "Technical Depth (Chiều sâu kiến thức)")
        c3 = _parse_criterion(data, "problem_solving", "Problem Solving (Tư duy giải quyết vấn đề)")
        c4 = _parse_criterion(data, "communication_voice", "Communication & Voice (Giao tiếp & Giọng nói)")
        overall = round((c1.score + c2.score + c3.score + c4.score) / 4.0, 2)

        return EvaluationResult(
            technical_accuracy=c1,
            technical_depth=c2,
            problem_solving=c3,
            communication_voice=c4,
            overall_score=overall,
            strengths=_ensure_list(data.get("strengths"), ["Trả lời đúng trọng tâm cơ bản."]),
            improvements=_ensure_list(data.get("improvements"), ["Cần đào sâu hơn ví dụ thực tế."]),
            recommendations=_ensure_list(data.get("recommendations"), ["Ôn lại kiến trúc hệ thống và tối ưu độ trễ."]),
            avg_wpm=avg_wpm,
            avg_pause_ratio=avg_pause,
            total_fillers=total_fillers,
            total_duration_sec=total_dur,
            turn_count=len(turns),
            latency_sec=round(time.perf_counter() - t0, 2),
            used_fallback=False,
        )
    except Exception:
        # Fallback định lượng an toàn khi Ollama gặp sự cố
        avg_words = sum(len(t.answer_corrected.split()) for t in turns) / len(turns)
        tech_score = _clamp_score(5.5 + min(3.0, avg_words / 15.0))
        comm_score = _clamp_score(8.0 - min(2.5, total_fillers * 0.4) - (1.0 if avg_pause > 0.35 else 0.0))
        overall = round((tech_score * 3 + comm_score) / 4.0, 2)
        return EvaluationResult(
            technical_accuracy=CriterionScore("Technical Accuracy (Độ chính xác kỹ thuật)", tech_score, "Ước lượng dự phòng (Ollama không phản hồi)."),
            technical_depth=CriterionScore("Technical Depth (Chiều sâu kiến thức)", tech_score, "Ước lượng dự phòng theo độ dài câu trả lời."),
            problem_solving=CriterionScore("Problem Solving (Tư duy giải quyết vấn đề)", tech_score, "Ước lượng dự phòng."),
            communication_voice=CriterionScore("Communication & Voice (Giao tiếp & Giọng nói)", comm_score, f"Tốc độ TB {avg_wpm} WPM, khoảng lặng {avg_pause*100:.1f}%, {total_fillers} từ đệm."),
            overall_score=overall,
            strengths=["Hoàn thành đầy đủ các lượt trả lời phỏng vấn."],
            improvements=["Kiểm tra lại dịch vụ Ollama local để nhận phân tích chi tiết hơn."],
            recommendations=["Tiếp tục luyện trả lời súc tích và giảm từ đệm."],
            avg_wpm=avg_wpm,
            avg_pause_ratio=avg_pause,
            total_fillers=total_fillers,
            total_duration_sec=total_dur,
            turn_count=len(turns),
            latency_sec=round(time.perf_counter() - t0, 2),
            used_fallback=True,
        )


def format_evaluation_markdown(res: EvaluationResult, role_topic: str) -> str:
    warn = (
        "\n> ⚠️ **Lưu ý:** Không thể kết nối Ollama hoặc JSON lệch định dạng — hệ thống đang hiển thị điểm ước lượng dự phòng. Hãy kiểm tra `ollama serve` và model `qwen2.5:3b`.\n\n"
        if res.used_fallback
        else ""
    )
    criteria = [
        res.technical_accuracy,
        res.technical_depth,
        res.problem_solving,
        res.communication_voice,
    ]
    rows = "\n".join(f"| {c.name} | **{c.score}/10** | {c.comment} |" for c in criteria)
    strengths = "\n".join(f"- {s}" for s in res.strengths)
    improvements = "\n".join(f"- {s}" for s in res.improvements)
    recs = "\n".join(f"- {s}" for s in res.recommendations)

    return (
        f"## Báo cáo Đánh giá Phỏng vấn ({role_topic})\n"
        f"**Điểm tổng kết:** **`{res.overall_score}/10`** | "
        f"**Speech Metrics:** `{res.turn_count} lượt` | Tổng `{res.total_duration_sec}s` | "
        f"Tốc độ TB `{res.avg_wpm} WPM` | Khoảng lặng TB `{res.avg_pause_ratio*100:.1f}%` | "
        f"Tổng từ đệm `{res.total_fillers}` *(Thời gian chấm: {res.latency_sec}s)*\n"
        f"{warn}\n"
        f"### 1. Bảng điểm Rubric (thang 10)\n"
        f"| Tiêu chí | Điểm | Nhận xét |\n"
        f"| :--- | :---: | :--- |\n"
        f"{rows}\n\n"
        f"### 2. Điểm mạnh nổi bật\n{strengths}\n\n"
        f"### 3. Điểm cần cải thiện\n{improvements}\n\n"
        f"### 4. Khuyến nghị học tập tiếp theo\n{recs}\n"
    )


def evaluate_interview(memory: InterviewMemory) -> tuple[str, float]:
    """Chấm điểm cuối buổi và trả về (markdown_report, latency_sec)."""
    if not memory.turns:
        return "⚠️ Chưa có lượt trả lời nào để đánh giá. Hãy phỏng vấn ít nhất 1 câu trước.", 0.0
    res = evaluate_interview_structured(memory, temperature=0.0)
    return format_evaluation_markdown(res, memory.role_topic), res.latency_sec
