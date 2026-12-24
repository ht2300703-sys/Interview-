import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
import requests
from pydantic import BaseModel, Field, StrictFloat

from src.agents.interviewer import detect_answer_red_flags
from src.agents.memory import InterviewMemory, get_level_profile, infer_candidate_level
from src.audio.post_correction import _apply_phonetic_it_map
from src.config import OLLAMA_BASE_URL, OLLAMA_MODEL
from src.rag.retriever import DEFAULT_QUESTION_BANK, extract_tech_keywords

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


EVALUATOR_JSON_SYSTEM = """Bạn là Senior Technical Evaluator thẳng thắn, khách quan và khắt khe trong hệ thống phỏng vấn kỹ thuật IT.
Nhiệm vụ: Đánh giá đúng thực lực ứng viên dựa trên câu trả lời thực tế, các cảnh báo lỗ hổng (nếu có) và chỉ số giọng nói (nếu có audio). Trả về DUY NHẤT một đối tượng JSON hợp lệ theo cấu trúc:
{
  "technical_accuracy": {"score": 7.5, "comment": "Nhận xét thẳng thắn kỹ thuật đúng/sai kèm dẫn chứng"},
  "technical_depth": {"score": 7.0, "comment": "Đánh giá thực chất mức độ hiểu cơ chế bên dưới (hay chỉ làm theo cảm tính)"},
  "problem_solving": {"score": 7.5, "comment": "Đánh giá thẳng cách xử lý bottleneck, edge case, bảo mật và lỗi hệ thống"},
  "communication_voice": {"score": 8.0, "comment": "Đánh giá cấu trúc trình bày mạch lạc (và giọng nói nếu có audio)"},
  "strengths": ["Điểm mạnh thực sự có trong câu trả lời (hoặc ghi thẳng chưa có điểm mạnh kỹ thuật đạt chuẩn)"],
  "improvements": ["Lỗ hổng kỹ thuật/bảo mật cụ thể cần khắc phục", "Lỗ hổng 2"],
  "recommendations": ["Hành động học/thực hành cụ thể gắn với công nghệ rõ ràng", "Khuyến nghị 2"]
}
Thang neo điểm (0.0 đến 10.0): 0-4 sai kiến thức cơ bản, làm chắp vá thiếu nền tảng hoặc có lỗ hổng bảo mật/kiến trúc nghiêm trọng; 5-6.5 đúng ý cơ bản nhưng thiếu chiều sâu; 7-8.5 đúng kỹ thuật, có ví dụ hoặc số liệu thực tế; 9-10 chuyên sâu, phân tích rõ trade-off và định lượng.
Quy tắc bắt buộc:
1. PHONG CÁCH THẲNG THẮN, KHÔNG NỊNH: Lịch sự nhưng nói thẳng thực trạng. Nếu ứng viên hổng kiến thức nền, nhầm khái niệm hoặc làm theo kiểu cảm tính (vibe-coding, bỏ qua bảo mật/kiểm thử), phải kết luận rõ là chưa đạt yêu cầu kỹ thuật để triển khai thực tế.
2. CHỈ đánh giá đúng những gì ỨNG VIÊN thực sự trả lời; KHÔNG gán công nghệ từ tên chủ đề thành ý ứng viên đã làm khi ứng viên nói "chưa xài" hoặc "không biết".
3. Nếu có cảnh báo lỗ hổng nghiêm trọng, BẮT BUỘC chấm điểm kỹ thuật thấp (dưới 4.5) và nêu thẳng trong nhận xét.
4. CẤM tự bịa hoặc đảo ngược lỗi thành điểm mạnh (ví dụ: tuyệt đối KHÔNG viết "không dùng API key hardcode" khi ứng viên vừa thừa nhận hardcode). Nếu không có điểm mạnh kỹ thuật, chỉ ghi "Chưa thể hiện được điểm mạnh kỹ thuật rõ ràng; mới dừng ở ý tưởng bài toán ban đầu."
5. Nếu phiên phỏng vấn không có audio, KHÔNG nhận xét tốc độ nói hay khoảng lặng; chỉ chấm communication_voice theo độ rõ ràng, mạch lạc và mức độ lặp từ đệm văn bản.
6. KHÔNG giải thích ngoài JSON."""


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
    answer_excerpt: str = ""
    question_id: str = ""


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


class _RubricItem(BaseModel):
    score: StrictFloat = Field(ge=0, le=10, allow_inf_nan=False)
    comment: str = Field(min_length=1, pattern=r"\S")


class _RubricScores(BaseModel):
    technical_accuracy: _RubricItem
    technical_depth: _RubricItem
    problem_solving: _RubricItem
    communication_voice: _RubricItem


def _criterion(item: _RubricItem, label: str) -> CriterionScore:
    return CriterionScore(label, round(item.score, 1), item.comment.strip())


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


def _extract_positive_tech_terms(norm_answer: str) -> list[str]:
    """Lọc các thuật ngữ công nghệ ứng viên thực sự dùng (loại trừ từ bị phủ định như 'chưa xài Redis')."""
    lowered = norm_answer.lower()
    positive: list[str] = []
    for term in extract_tech_keywords(norm_answer):
        neg_pat = rf"(?:chưa\s+(?:có\s+)?(?:xài|dùng|làm)|không\s+(?:có\s+)?(?:xài|dùng|biết|làm))\s+(?:[\wÀ-ỹ]+\s+){{0,4}}{re.escape(term.lower())}\b"
        if not re.search(neg_pat, lowered):
            positive.append(term)
    return positive


def _find_missing_expected_points(norm_answer: str, ref_pts: list[str]) -> list[str]:
    """Lọc các ý trong expected_points thực sự chưa được ứng viên đề cập (tránh báo thiếu ý đã giải thích)."""
    ans_tokens = {w for w in re.findall(r"[a-zA-ZÀ-ỹ0-9_]+", (norm_answer or "").lower()) if len(w) >= 3}
    missing: list[str] = []
    for pt in ref_pts:
        pt_tokens = {w for w in re.findall(r"[a-zA-ZÀ-ỹ0-9_]+", pt.lower()) if len(w) >= 3}
        if not pt_tokens:
            continue
        overlap = len(ans_tokens & pt_tokens) / len(pt_tokens)
        if overlap < 0.28:
            missing.append(pt)
    return missing


def _build_turn_analysis(
    memory: InterviewMemory,
    expected_map: dict[str, list[str]],
    has_voice: bool,
) -> tuple[list[str], list[QuestionReview], list[str]]:
    """Tạo transcript chống Question-to-Answer Leakage, bảng question_reviews bằng Python và danh sách red flags."""
    transcript_lines: list[str] = []
    reviews: list[QuestionReview] = []
    severe_flags: list[str] = []
    compact_mode = len(memory.turns) >= 5

    for idx, t in enumerate(memory.turns, 1):
        norm_ans = _apply_phonetic_it_map(t.answer_corrected or "", memory.role_topic)
        turn_flags = detect_answer_red_flags(norm_ans, role_topic=memory.role_topic, topic=t.topic or "")
        turn_severe = [desc for desc, sev in turn_flags if sev]
        for desc in turn_severe:
            if desc not in severe_flags:
                severe_flags.append(desc)

        pos_terms = _extract_positive_tech_terms(norm_ans)
        if turn_severe:
            severe_blob = " ".join(turn_severe).lower()
            pos_terms = [term for term in pos_terms if term.lower() not in severe_blob]
        ref_pts = expected_map.get(t.question_id or "", [])
        missing_pts = _find_missing_expected_points(norm_ans, ref_pts) if ref_pts else []
        topic_label = t.topic or "Tổng quan"

        covered_txt = f"Nhắc tới: {', '.join(pos_terms[:5])}" if pos_terms else "Chưa nêu kỹ thuật cụ thể."
        if turn_severe:
            missing_txt = "; ".join(turn_severe[:2])
        elif turn_flags:
            missing_txt = turn_flags[0][0]
        elif missing_pts:
            missing_txt = f"Cần đào sâu thêm: {missing_pts[0]}"
        else:
            missing_txt = "Đã bao phủ các ý chính." if ref_pts else "Không ghi nhận lỗ hổng lớn."

        reviews.append(QuestionReview(
            turn=idx, topic=topic_label, covered=covered_txt, missing=missing_txt,
            answer_excerpt=t.answer_corrected[:200], question_id=t.question_id,
        ))

        voice_line = (
            f"\n- Speech: {t.duration_sec}s, {t.wpm} WPM, khoảng lặng {t.pause_ratio*100:.1f}%, {t.filler_count} từ đệm"
            if t.duration_sec > 0
            else (f"\n- Từ đệm trong văn bản: {t.filler_count}" if t.filler_count > 0 else "")
        )
        flag_line = (
            f"\n- Cảnh báo lỗ hổng phát hiện: {'; '.join(turn_severe)}"
            if turn_severe
            else (f"\n- Lưu ý: {turn_flags[0][0]}" if turn_flags else "")
        )
        ref_line = f"\n- Ý còn thiếu theo tiêu chí: {'; '.join(missing_pts[:2])}" if missing_pts else ""
        prompt_ans = (norm_ans[:380] + "...") if (compact_mode and len(norm_ans) > 380) else norm_ans
        # Chỉ gửi tên chủ đề thay vì câu hỏi dài của Interviewer để tránh 3B gán ý câu hỏi thành câu trả lời ứng viên
        transcript_lines.append(
            f"Lượt {idx} [Chủ đề: {topic_label}]:{ref_line}\n"
            f"- Câu trả lời của ứng viên: {prompt_ans}{flag_line}{voice_line}"
        )

    return transcript_lines, reviews, severe_flags


def evaluate_interview_structured(memory: InterviewMemory, temperature: float = 0.0) -> EvaluationResult:
    """Chấm điểm cuối buổi theo Rubric 4 tiêu chí dạng Hybrid (Python neo điểm/reviews + LLM nhận xét gọn)."""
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

    spoken = [t for t in turns if t.duration_sec > 0]
    avg_wpm = round(sum(t.wpm for t in spoken) / len(spoken), 1) if spoken else 0.0
    avg_pause = round(sum(t.pause_ratio for t in spoken) / len(spoken), 3) if spoken else 0.0
    total_fillers = sum(t.filler_count for t in turns)
    total_dur = round(sum(t.duration_sec for t in turns), 1)
    has_voice = total_dur > 0.0
    expected_map = _get_expected_points_map(memory)

    transcript_lines, py_reviews, severe_flags = _build_turn_analysis(memory, expected_map, has_voice)

    voice_summary = (
        f"Tổng hợp giọng nói: {len(spoken)}/{len(turns)} lượt có âm thanh | Tổng thời lượng {total_dur}s | "
        f"Tốc độ TB {avg_wpm} WPM | Khoảng lặng TB {avg_pause*100:.1f}% | Tổng từ đệm {total_fillers}"
        if has_voice
        else f"Chế độ: Nhập văn bản ({len(turns)} lượt, không có audio, tổng từ đệm {total_fillers} — chỉ chấm communication_voice theo độ mạch lạc văn bản)."
    )
    flag_summary = (
        f"\nCẢNH BÁO TỔNG HỢP ({len(severe_flags)} lỗ hổng nghiêm trọng): " + "; ".join(severe_flags[:5])
        if severe_flags
        else ""
    )

    scorecard = memory.topic_scorecard_summary()
    scorecard_txt = (
        " | Scorecard theo mảng: " + ", ".join(f"{k}: {v}/10" for k, v in scorecard.items())
        if scorecard
        else ""
    )
    running_summary = (
        f"\nĐiểm theo dõi từng lượt (Python): TB {memory.running_avg_score()}/10 (mức: {memory.candidate_tier()}){scorecard_txt}."
        if memory.turn_scores
        else ""
    )
    resolved_lvl = memory.candidate_level
    if resolved_lvl == "auto":
        joined_answers = " ".join(t.answer_corrected for t in turns[:2])
        resolved_lvl = infer_candidate_level(f"{memory.role_topic} {joined_answers}") or "junior"
    _, lvl_profile = get_level_profile(resolved_lvl)

    phase_notes = []
    if getattr(memory, "behavioral_done", False):
        phase_notes.append("đã qua pha Behavioral (STAR)")
    if getattr(memory, "motivation_done", False):
        phase_notes.append("đã trao đổi Động lực/Mức độ khớp")
    if getattr(memory, "candidate_asked_question", False):
        phase_notes.append("ứng viên chủ động đặt câu hỏi ngược ở cuối buổi")
    phase_summary = (
        "\nTiến trình phỏng vấn: " + ", ".join(phase_notes) + "."
        if phase_notes
        else ""
    )

    user_prompt = (
        f"Vị trí phỏng vấn: {memory.role_topic}\n"
        f"Cấp độ kỳ vọng: {lvl_profile['label']} — {lvl_profile['evaluator_instruction']}\n"
        f"{voice_summary}{running_summary}{phase_summary}{flag_summary}\n\n"
        f"=== TRANSCRIPT ===\n" + "\n\n".join(transcript_lines)
    )

    # Trần điểm định lượng (Score Cap) chống lỗi nén điểm của model 3B khi ứng viên có nhiều lỗ hổng nghiêm trọng
    if len(severe_flags) >= 4:
        tech_cap = 4.5
    elif len(severe_flags) >= 2:
        tech_cap = 5.0
    elif len(severe_flags) == 1:
        tech_cap = 6.5
    else:
        tech_cap = 10.0

    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            allow_redirects=False, proxies={"http": "", "https": "", "all": ""},
            json={
                "model": OLLAMA_MODEL,
                "format": "json",
                "messages": [
                    {"role": "system", "content": EVALUATOR_JSON_SYSTEM},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "options": {"temperature": temperature, "num_predict": 480},
            },
            timeout=120,
        )
        resp.raise_for_status()
        data = _parse_json_dict(resp.json()["message"]["content"])

        scores = _RubricScores.model_validate(data)
        c1 = _criterion(scores.technical_accuracy, "Technical Accuracy (Độ chính xác kỹ thuật)")
        c2 = _criterion(scores.technical_depth, "Technical Depth (Chiều sâu kiến thức)")
        c3 = _criterion(scores.problem_solving, "Problem Solving (Tư duy giải quyết vấn đề)")
        c4 = _criterion(scores.communication_voice, "Communication & Voice (Giao tiếp & Giọng nói)")

        c1.score = min(c1.score, tech_cap)
        c2.score = min(c2.score, tech_cap)
        c3.score = min(c3.score, tech_cap)
        if not has_voice:
            if total_fillers >= 8:
                c4.score = min(c4.score, 5.5)
            elif total_fillers >= 4:
                c4.score = min(c4.score, 6.5)
            overall = round(0.30 * c1.score + 0.30 * c2.score + 0.30 * c3.score + 0.10 * c4.score, 2)
        else:
            overall = round((c1.score + c2.score + c3.score + c4.score) / 4.0, 2)

        strengths = _ensure_list(data.get("strengths"), ["Trả lời đúng trọng tâm cơ bản."])
        if len(severe_flags) >= 2:
            # Lọc bỏ điểm mạnh bị 3B bịa ngược từ red flag (vd: "không dùng API key hardcode")
            strengths = [
                s for s in strengths
                if not any(tok in s.lower() for tok in ("api key", "hardcode", "bảo mật", "react"))
            ]
            if not strengths or len(severe_flags) >= 3:
                strengths = ["Chưa thể hiện được điểm mạnh kỹ thuật đạt chuẩn; mới dừng ở ý tưởng bài toán ban đầu."]

        improvements = _ensure_list(data.get("improvements"), ["Cần bổ sung phân tích trade-off và failure mode cụ thể."])
        for sf in reversed(severe_flags[:3]):
            if not any(sf.lower()[:24] in imp.lower() for imp in improvements):
                improvements.insert(0, sf)
        if len(severe_flags) >= 3:
            improvements.insert(
                0,
                "Có nhiều cảnh báo theo quy tắc. Hãy đối chiếu từng câu trả lời trước khi kết luận.",
            )

        return EvaluationResult(
            technical_accuracy=c1,
            technical_depth=c2,
            problem_solving=c3,
            communication_voice=c4,
            overall_score=overall,
            strengths=strengths,
            improvements=improvements[:6],
            recommendations=_ensure_list(data.get("recommendations"), ["Thực hành thiết kế kịch bản xử lý lỗi và đo lường P95 latency."]),
            question_reviews=py_reviews,
            avg_wpm=avg_wpm,
            avg_pause_ratio=avg_pause,
            total_fillers=total_fillers,
            total_duration_sec=total_dur,
            turn_count=len(turns),
            latency_sec=round(time.perf_counter() - t0, 2),
            used_fallback=False,
        )
    except Exception as exc:
        print(f"[Evaluator] Dùng ước lượng dự phòng ({type(exc).__name__}).", file=sys.stderr)
        # Fallback định lượng an toàn khi Ollama gặp sự cố (vẫn giữ tech_cap, py_reviews và nhánh text-only)
        avg_words = sum(len(t.answer_corrected.split()) for t in turns) / len(turns)
        tech_score = min(_clamp_score(5.5 + min(3.0, avg_words / 15.0)), tech_cap)
        comm_score = _clamp_score(8.0 - min(2.5, total_fillers * 0.4) - (1.0 if (has_voice and avg_pause > 0.35) else 0.0))
        overall = (
            round(0.30 * tech_score * 3 + 0.10 * comm_score, 2)
            if not has_voice
            else round((tech_score * 3 + comm_score) / 4.0, 2)
        )
        comm_comment = (
            f"Tốc độ TB {avg_wpm} WPM, khoảng lặng {avg_pause*100:.1f}%, {total_fillers} từ đệm."
            if has_voice
            else f"Chế độ nhập văn bản ({total_fillers} từ đệm; ước lượng dự phòng)."
        )
        return EvaluationResult(
            technical_accuracy=CriterionScore("Technical Accuracy (Độ chính xác kỹ thuật)", tech_score, "Ước lượng dự phòng (Ollama không phản hồi JSON chuẩn)."),
            technical_depth=CriterionScore("Technical Depth (Chiều sâu kiến thức)", tech_score, "Ước lượng dự phòng theo độ dài câu trả lời."),
            problem_solving=CriterionScore("Problem Solving (Tư duy giải quyết vấn đề)", tech_score, "Ước lượng dự phòng."),
            communication_voice=CriterionScore("Communication & Voice (Giao tiếp & Giọng nói)", comm_score, comm_comment),
            overall_score=overall,
            strengths=["Chưa đủ căn cứ để kết luận khi chấm dự phòng."],
            improvements=severe_flags[:3] or ["Kiểm tra lại dịch vụ Ollama local để nhận phân tích chi tiết hơn."],
            recommendations=["Tiếp tục luyện trả lời súc tích và giảm từ đệm."],
            question_reviews=py_reviews,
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
        def cell(value: str) -> str:
            return " ".join(value.split()).replace("|", r"\|")

        review_rows = "\n".join(
            f"| Lượt {r.turn} ({cell(r.topic)}) | {cell(r.answer_excerpt)} | {cell(r.covered)} | {cell(r.missing)} |"
            for r in res.question_reviews
        )
        review_section = (
            f"\n### 2. Phân tích chi tiết theo từng lượt\n"
            f"| Lượt / Chủ đề | Đầu câu trả lời (tối đa 200 ký tự) | Đã nêu được | Còn thiếu / Rủi ro |\n"
            f"| :--- | :--- | :--- | :--- |\n"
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
