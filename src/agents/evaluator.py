import json
import os
import time
from dataclasses import dataclass, field
import requests

from src.agents.memory import InterviewMemory
from src.config import OLLAMA_BASE_URL, OLLAMA_MODEL
from src.rag.retriever import DEFAULT_QUESTION_BANK

_BANK_EXPECTED_CACHE: dict[str, list[str]] | None = None


def _get_expected_points_map(memory: InterviewMemory) -> dict[str, list[str]]:
    global _BANK_EXPECTED_CACHE
    if _BANK_EXPECTED_CACHE is None:
        loaded: dict[str, list[str]] = {}
        if os.path.isfile(DEFAULT_QUESTION_BANK):
            try:
                with open(DEFAULT_QUESTION_BANK, "r", encoding="utf-8") as f:
                    for item in json.load(f):
                        qid = str(item.get("id", "")).strip()
                        pts = item.get("expected_points") or []
                        if qid and isinstance(pts, list):
                            loaded[qid] = [str(x).strip() for x in pts if str(x).strip()]
            except Exception:
                pass
        _BANK_EXPECTED_CACHE = loaded

    merged = dict(_BANK_EXPECTED_CACHE)
    for q in memory.planned_questions:
        if q.id and q.expected_points:
            merged[q.id] = list(q.expected_points)
    return merged


EVALUATOR_JSON_SYSTEM = """Bạn là Senior Technical Evaluator & Speech Coach trong hệ thống phỏng vấn kỹ thuật IT.
Nhiệm vụ: Đánh giá sâu dựa trên bằng chứng từ transcript, tiêu chí tham chiếu của từng câu hỏi (nếu có) và chỉ số giọng nói (nếu có audio). Trả về DUY NHẤT một đối tượng JSON hợp lệ theo cấu trúc:
{
  "technical_accuracy": {"score": 7.5, "comment": "Nêu rõ kỹ thuật ứng viên đúng/sai kèm dẫn chứng từ lượt trả lời"},
  "technical_depth": {"score": 7.0, "comment": "Đánh giá mức độ hiểu cơ chế bên dưới, số liệu hoặc trade-off thực tế"},
  "problem_solving": {"score": 7.5, "comment": "Đánh giá khả năng xử lý bottleneck, edge case, failure mode"},
  "communication_voice": {"score": 8.0, "comment": "Đánh giá cấu trúc trình bày mạch lạc (và giọng nói nếu có audio)"},
  "question_reviews": [
    {"turn": 1, "topic": "Tên chủ đề", "covered": "Ý kỹ thuật cụ thể ứng viên đã nêu đúng", "missing": "Ý/trade-off/rủi ro cụ thể còn thiếu (hoặc 'Đã bao phủ tốt')"}
  ],
  "strengths": ["Điểm mạnh cụ thể gắn với công nghệ/ví dụ ứng viên đã nêu", "Điểm mạnh 2"],
  "improvements": ["Lỗ hổng kỹ thuật cụ thể còn thiếu (kèm tên cơ chế/rủi ro)", "Lỗ hổng 2"],
  "recommendations": ["Hành động học/thực hành cụ thể gắn với công nghệ/pattern rõ ràng", "Khuyến nghị 2"]
}
Thang neo điểm (0.0 đến 10.0): 0-4 sai/lạc đề; 5-6.5 đúng ý cơ bản nhưng thiếu chiều sâu; 7-8.5 đúng kỹ thuật, có ví dụ hoặc số liệu thực tế; 9-10 chuyên sâu, phân tích rõ trade-off và định lượng.
Quy tắc bắt buộc:
1. Chỉ đánh giá nội dung ỨNG VIÊN trả lời; KHÔNG trừ điểm vì khái niệm hoặc nhận định sai do người phỏng vấn tự đưa ra.
2. Đọc kỹ toàn bộ các lượt trả lời (kể cả thuật ngữ IT bị phiên âm tiếng Việt do ASR) và KHÔNG khuyên lặp lại kỹ thuật ứng viên đã nêu.
3. CẤM viết nhận xét và khuyến nghị chung chung kiểu "cần đi sâu hơn", "tìm hiểu thêm phương pháp tối ưu"; mọi điểm yếu và khuyến nghị phải gọi đúng tên kỹ thuật/cơ chế/trade-off cụ thể.
4. KHÔNG tự bịa thuật ngữ không có trong transcript. Nếu phiên phỏng vấn không có audio, KHÔNG nhận xét tốc độ nói, khoảng lặng hay từ đệm; chỉ chấm communication_voice theo độ rõ ràng và mạch lạc văn bản.
5. KHÔNG giải thích ngoài JSON."""


@dataclass
class CriterionScore:
    name: str
    score: float
    comment: str


@dataclass
class QuestionReview:
    turn: int
    topic: str
    covered: str
    missing: str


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
    question_reviews: list[QuestionReview] = field(default_factory=list)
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


def _parse_question_reviews(val) -> list[QuestionReview]:
    if not isinstance(val, list):
        return []
    reviews: list[QuestionReview] = []
    for idx, item in enumerate(val, 1):
        if not isinstance(item, dict):
            continue
        try:
            turn_num = int(item.get("turn", idx))
        except (TypeError, ValueError):
            turn_num = idx
        topic = str(item.get("topic", "Tổng quan")).strip() or "Tổng quan"
        covered = str(item.get("covered", "")).strip()
        missing = str(item.get("missing", "")).strip()
        if covered or missing:
            reviews.append(
                QuestionReview(
                    turn=turn_num,
                    topic=topic,
                    covered=covered or "Chưa ghi nhận rõ.",
                    missing=missing or "Không có lỗ hổng lớn.",
                )
            )
    return reviews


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
    has_voice = total_dur > 0.0
    expected_map = _get_expected_points_map(memory)

    transcript_lines = []
    for idx, t in enumerate(turns, 1):
        voice_line = (
            f"\n- Speech: {t.duration_sec}s, {t.wpm} WPM, khoảng lặng {t.pause_ratio*100:.1f}%, {t.filler_count} từ đệm"
            if has_voice
            else ""
        )
        ref_pts = expected_map.get(t.question_id or "", [])
        ref_line = (
            f"\n- Tiêu chí tham chiếu của câu hỏi (chỉ để đối chiếu Đạt/Thiếu): {'; '.join(ref_pts)}"
            if ref_pts
            else ""
        )
        topic_tag = f" [{t.topic}]" if t.topic else ""
        transcript_lines.append(
            f"Lượt {idx}{topic_tag}:\n- Câu hỏi: {t.question}{ref_line}\n- Trả lời của ứng viên: {t.answer_corrected}{voice_line}"
        )

    voice_summary = (
        f"Tổng hợp giọng nói: {len(turns)} lượt | Tổng thời lượng {total_dur}s | "
        f"Tốc độ TB {avg_wpm} WPM | Khoảng lặng TB {avg_pause*100:.1f}% | Tổng từ đệm {total_fillers}"
        if has_voice
        else f"Chế độ: Nhập văn bản ({len(turns)} lượt, không có audio — chỉ chấm communication_voice theo độ mạch lạc văn bản, không nhận xét tốc độ nói/giọng nói)."
    )

    user_prompt = (
        f"Vị trí phỏng vấn: {memory.role_topic}\n"
        f"{voice_summary}\n\n"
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
                "options": {"temperature": temperature, "num_predict": 900},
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
            improvements=_ensure_list(data.get("improvements"), ["Cần bổ sung phân tích trade-off và failure mode cụ thể."]),
            recommendations=_ensure_list(data.get("recommendations"), ["Thực hành thiết kế kịch bản xử lý lỗi và đo lường P95 latency."]),
            question_reviews=_parse_question_reviews(data.get("question_reviews")),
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

    metrics_summary = (
        f"**Speech Metrics:** `{res.turn_count} lượt` | Tổng `{res.total_duration_sec}s` | "
        f"Tốc độ TB `{res.avg_wpm} WPM` | Khoảng lặng TB `{res.avg_pause_ratio*100:.1f}%` | "
        f"Tổng từ đệm `{res.total_fillers}`"
        if res.total_duration_sec > 0.0
        else f"**Chế độ:** `Nhập văn bản ({res.turn_count} lượt, không đo Speech Metrics)`"
    )

    review_section = ""
    if res.question_reviews:
        review_rows = "\n".join(
            f"| Lượt {r.turn} ({r.topic}) | {r.covered} | {r.missing} |"
            for r in res.question_reviews
        )
        review_section = (
            f"\n### 2. Phân tích chi tiết theo từng lượt\n"
            f"| Lượt / Chủ đề | Đã nêu được | Còn thiếu / Rủi ro |\n"
            f"| :--- | :--- | :--- |\n"
            f"{review_rows}\n"
        )
        sec_strengths, sec_improve, sec_recs = "3", "4", "5"
    else:
        sec_strengths, sec_improve, sec_recs = "2", "3", "4"

    return (
        f"## Báo cáo Đánh giá Phỏng vấn ({role_topic})\n"
        f"**Điểm tổng kết:** **`{res.overall_score}/10`** | "
        f"{metrics_summary} *(Thời gian chấm: {res.latency_sec}s)*\n"
        f"{warn}\n"
        f"### 1. Bảng điểm Rubric (thang 10)\n"
        f"| Tiêu chí | Điểm | Nhận xét |\n"
        f"| :--- | :---: | :--- |\n"
        f"{rows}\n"
        f"{review_section}\n"
        f"### {sec_strengths}. Điểm mạnh nổi bật\n{strengths}\n\n"
        f"### {sec_improve}. Điểm cần cải thiện\n{improvements}\n\n"
        f"### {sec_recs}. Khuyến nghị học tập tiếp theo\n{recs}\n"
    )


def evaluate_interview(memory: InterviewMemory) -> tuple[str, float]:
    """Chấm điểm cuối buổi và trả về (markdown_report, latency_sec)."""
    if not memory.turns:
        return "⚠️ Chưa có lượt trả lời nào để đánh giá. Hãy phỏng vấn ít nhất 1 câu trước.", 0.0
    res = evaluate_interview_structured(memory, temperature=0.0)
    return format_evaluation_markdown(res, memory.role_topic), res.latency_sec
