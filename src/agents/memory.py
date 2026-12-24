from dataclasses import dataclass, field
import re
from typing import Any

from src.rag.retriever import QuestionItem

LEVEL_PROFILES: dict[str, dict[str, Any]] = {
    "intern_fresher": {
        "label": "Intern / Fresher (Sinh viên / mới ra trường)",
        "difficulty_weights": {"Junior": 1.4, "Middle": 0.9, "Senior": 0.45},
        "interviewer_instruction": (
            "Ứng viên ở mức Intern/Fresher (sinh viên hoặc mới ra trường). "
            "Tập trung kiểm tra nắm vững khái niệm cốt lõi, luồng chạy cơ bản và lý do chọn công cụ trong đồ án; "
            "tránh ép kiến trúc phân tán quy mô lớn vượt quá kinh nghiệm."
        ),
        "evaluator_instruction": (
            "Thang kỳ vọng Intern/Fresher: chấm cao (7.5-8.5) nếu hiểu đúng bản chất kỹ thuật và giải thích mạch lạc đồ án đã làm; "
            "không trừ điểm nặng vì thiếu kinh nghiệm vận hành production quy mô lớn."
        ),
    },
    "junior": {
        "label": "Junior (1–2 năm kinh nghiệm)",
        "difficulty_weights": {"Junior": 1.15, "Middle": 1.25, "Senior": 0.65},
        "interviewer_instruction": (
            "Ứng viên ở mức Junior (1–2 năm). "
            "Tập trung vào cách triển khai thực tế, cơ chế hoạt động, xử lý lỗi/edge case phổ biến và debug."
        ),
        "evaluator_instruction": (
            "Thang kỳ vọng Junior: yêu cầu nắm vững triển khai thực tế, hiểu cơ chế bên dưới và biết xử lý lỗi phổ biến; "
            "khuyến khích nhưng chưa bắt buộc thiết kế hệ thống quy mô lớn."
        ),
    },
    "middle": {
        "label": "Middle (2–4 năm kinh nghiệm)",
        "difficulty_weights": {"Junior": 0.55, "Middle": 1.35, "Senior": 1.15},
        "interviewer_instruction": (
            "Ứng viên ở mức Middle (2–4 năm). "
            "Bỏ qua câu định nghĩa sơ đẳng; xoáy sâu vào trade-off kỹ thuật, hiệu năng, bảo mật, vận hành staging/production và giám sát."
        ),
        "evaluator_instruction": (
            "Thang kỳ vọng Middle: yêu cầu phân tích được trade-off, có trải nghiệm xử lý sự cố/vận hành thực tế; "
            "nếu chỉ trả lời định nghĩa lý thuyết chung chung thì chấm tối đa mức trung bình (5.5-6.5)."
        ),
    },
    "senior": {
        "label": "Senior / Lead (4+ năm kinh nghiệm)",
        "difficulty_weights": {"Junior": 0.35, "Middle": 1.0, "Senior": 1.45},
        "interviewer_instruction": (
            "Ứng viên ở mức Senior/Lead (4+ năm). "
            "Hỏi sâu về thiết kế kiến trúc hệ thống, scalability, failure mode, bảo mật multi-tenant, cost control và quyết định kỹ thuật."
        ),
        "evaluator_instruction": (
            "Thang kỳ vọng Senior: chấm khắt khe về chiều sâu kiến trúc, định lượng trade-off, lường trước failure mode và khả năng mở rộng hệ thống."
        ),
    },
}


def normalize_candidate_level(raw: str | None) -> str:
    key = (raw or "").strip().lower()
    aliases = {
        "intern": "intern_fresher",
        "fresher": "intern_fresher",
        "intern_fresher": "intern_fresher",
        "student": "intern_fresher",
        "junior": "junior",
        "jr": "junior",
        "middle": "middle",
        "mid": "middle",
        "senior": "senior",
        "sr": "senior",
        "lead": "senior",
        "auto": "auto",
    }
    return aliases.get(key, "auto")


def infer_candidate_level(text: str) -> str | None:
    """Suy luận cấp độ ứng viên từ role_topic, CV hoặc lời tự giới thiệu."""
    lowered = (text or "").lower()
    if not lowered.strip():
        return None
    if re.search(r"\b(senior|lead|staff|principal)\b", lowered):
        return "senior"
    if re.search(r"\b(middle|mid-level|mid level)\b", lowered):
        return "middle"
    if re.search(r"\b(intern|thực tập|fresher|sinh viên|năm cuối|chưa ra trường|mới ra trường|mới tốt nghiệp)\b", lowered):
        return "intern_fresher"
    if re.search(r"\bjunior\b", lowered):
        return "junior"

    m = re.search(r"(\d+(?:[.,]\d+)?)\s*\+?\s*(?:năm|years?|yrs?)\s*(?:kinh nghiệm|exp|làm)?", lowered)
    if m:
        years = float(m.group(1).replace(",", "."))
        if years < 1.0:
            return "intern_fresher"
        if years < 2.0:
            return "junior"
        if years < 4.5:
            return "middle"
        return "senior"
    return None


def get_level_profile(level: str | None) -> tuple[str, dict[str, Any]]:
    norm = normalize_candidate_level(level)
    resolved = norm if norm in LEVEL_PROFILES else "junior"
    return resolved, LEVEL_PROFILES[resolved]

_DEPTH_SIGNALS = re.compile(
    r"(?:\d+\s*(?:%|ms|giây|s\b|gb|mb|k\b|triệu|lần)|p95|p99|ttft|trade[\s-]?off|"
    r"latency|throughput|bottleneck|fallback|circuit\s*breaker|distributed\s*lock|"
    r"cache\s*invalidation|atomic|lua\s*script|quantization|batching|kv\s*cache)",
    flags=re.IGNORECASE,
)


@dataclass
class ChecklistItem:
    topic: str
    status: str = "pending"  # "pending" | "passed" | "needs_improvement" | "failed"
    turns_spent: int = 0
    score: float = 0.0
    evidence: str = ""


@dataclass
class TurnRecord:
    question: str
    answer_raw: str
    answer_corrected: str
    wpm: float
    filler_count: int
    duration_sec: float
    pause_ratio: float = 0.0
    topic: str = ""
    is_followup: bool = False
    question_id: str = ""
    turn_score: float = 0.0
    red_flag_count: int = 0


@dataclass
class InterviewMemory:
    """Short-term + Episodic Memory lưu trạng thái buổi phỏng vấn (copy.deepcopy-safe cho gr.State)."""
    role_topic: str = "AI Engineer (RAG, LLM, Python)"
    candidate_level: str = "auto"
    analysis: Any = None
    planned_questions: list[QuestionItem] = field(default_factory=list)
    asked_question_ids: set[str] = field(default_factory=set)
    current_question: QuestionItem | None = None
    current_followups: int = 0
    turns: list[TurnRecord] = field(default_factory=list)
    history: list[dict[str, str]] = field(default_factory=list)
    notes_strengths: list[str] = field(default_factory=list)
    notes_gaps: list[str] = field(default_factory=list)
    turn_scores: list[float] = field(default_factory=list)
    severe_red_flag_total: int = 0
    closing_requests: int = 0
    interview_completed: bool = False
    completion_reason: str = ""
    phase: str = "warmup"  # warmup | deep_dive | behavioral | motivation | pressure | wrap_up | completed
    ownership_probed: bool = False
    ladder_depth: int = 0
    topic_scores: dict[str, list[float]] = field(default_factory=dict)
    covered_topics: list[str] = field(default_factory=list)
    checklist: list[ChecklistItem] = field(default_factory=list)
    pressure_asked: bool = False
    behavioral_turns: int = 0
    behavioral_done: bool = False
    motivation_done: bool = False
    candidate_asked_question: bool = False
    cv_project_overridden: bool = False
    sparse_turns: int = 0
    wrap_up_asked: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Tuần tự hóa toàn bộ trạng thái phiên sang JSON-safe dict để lưu SQLite."""
        from dataclasses import asdict

        return {
            "role_topic": self.role_topic,
            "candidate_level": self.candidate_level,
            "analysis": asdict(self.analysis) if self.analysis is not None else None,
            "planned_questions": [asdict(q) for q in self.planned_questions],
            "asked_question_ids": sorted(self.asked_question_ids),
            "current_question": asdict(self.current_question) if self.current_question is not None else None,
            "current_followups": self.current_followups,
            "turns": [asdict(t) for t in self.turns],
            "history": list(self.history),
            "notes_strengths": list(self.notes_strengths),
            "notes_gaps": list(self.notes_gaps),
            "turn_scores": list(self.turn_scores),
            "severe_red_flag_total": self.severe_red_flag_total,
            "closing_requests": self.closing_requests,
            "interview_completed": self.interview_completed,
            "completion_reason": self.completion_reason,
            "phase": self.phase,
            "ownership_probed": self.ownership_probed,
            "ladder_depth": self.ladder_depth,
            "topic_scores": {k: list(v) for k, v in self.topic_scores.items()},
            "covered_topics": list(self.covered_topics),
            "checklist": [asdict(c) for c in self.checklist],
            "pressure_asked": self.pressure_asked,
            "behavioral_turns": self.behavioral_turns,
            "behavioral_done": self.behavioral_done,
            "motivation_done": self.motivation_done,
            "candidate_asked_question": self.candidate_asked_question,
            "cv_project_overridden": self.cv_project_overridden,
            "sparse_turns": self.sparse_turns,
            "wrap_up_asked": self.wrap_up_asked,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "InterviewMemory":
        """Khôi phục InterviewMemory từ JSON dict đã lưu trong SQLite."""
        from src.agents.analyzer import CVJDAnalysis

        raw_an = data.get("analysis")
        analysis = CVJDAnalysis(**raw_an) if isinstance(raw_an, dict) else None
        raw_cur = data.get("current_question")
        cur_q = QuestionItem(**raw_cur) if isinstance(raw_cur, dict) else None

        return cls(
            role_topic=str(data.get("role_topic", "AI Engineer (RAG, LLM, Python)")),
            candidate_level=str(data.get("candidate_level", "auto")),
            analysis=analysis,
            planned_questions=[QuestionItem(**q) for q in (data.get("planned_questions") or []) if isinstance(q, dict)],
            asked_question_ids=set(data.get("asked_question_ids") or []),
            current_question=cur_q,
            current_followups=int(data.get("current_followups", 0)),
            turns=[TurnRecord(**t) for t in (data.get("turns") or []) if isinstance(t, dict)],
            history=list(data.get("history") or []),
            notes_strengths=list(data.get("notes_strengths") or []),
            notes_gaps=list(data.get("notes_gaps") or []),
            turn_scores=[float(x) for x in (data.get("turn_scores") or [])],
            severe_red_flag_total=int(data.get("severe_red_flag_total", 0)),
            closing_requests=int(data.get("closing_requests", 0)),
            interview_completed=bool(data.get("interview_completed", False)),
            completion_reason=str(data.get("completion_reason", "")),
            phase=str(data.get("phase", "warmup")),
            ownership_probed=bool(data.get("ownership_probed", False)),
            ladder_depth=int(data.get("ladder_depth", 0)),
            topic_scores={str(k): [float(v) for v in vals] for k, vals in (data.get("topic_scores") or {}).items()},
            covered_topics=list(data.get("covered_topics") or []),
            checklist=[ChecklistItem(**c) for c in (data.get("checklist") or []) if isinstance(c, dict)],
            pressure_asked=bool(data.get("pressure_asked", False)),
            behavioral_turns=int(data.get("behavioral_turns", 0)),
            behavioral_done=bool(data.get("behavioral_done", False)),
            motivation_done=bool(data.get("motivation_done", False)),
            candidate_asked_question=bool(data.get("candidate_asked_question", False)),
            cv_project_overridden=bool(data.get("cv_project_overridden", False)),
            sparse_turns=int(data.get("sparse_turns", 0)),
            wrap_up_asked=bool(data.get("wrap_up_asked", False)),
        )

    def init_checklist(self, max_items: int = 4) -> None:
        """Khởi tạo Checklist các mảng năng lực cần kiểm chứng (mỗi mục 1 topic độc nhất)."""
        seen: set[str] = set()
        items: list[ChecklistItem] = []
        for q in self.planned_questions:
            t = (q.topic or "").strip()
            if t and t.lower() not in seen:
                seen.add(t.lower())
                items.append(ChecklistItem(topic=t))
                if len(items) >= max_items:
                    break
        self.checklist = items

    def update_checklist(
        self,
        topic: str,
        score: float,
        severe_count: int = 0,
        evidence: str = "",
    ) -> None:
        """Cập nhật trạng thái 1 mục trong Checklist sau khi ứng viên trả lời."""
        t_low = (topic or "").strip().lower()
        if not t_low or not self.checklist:
            return
        for item in self.checklist:
            if item.topic.lower() == t_low:
                item.turns_spent += 1
                item.score = round(score, 1) if item.turns_spent == 1 else round((item.score + score) / 2.0, 1)
                if evidence:
                    item.evidence = evidence[:120]
                if severe_count > 0 or item.score < 4.5:
                    item.status = "failed"
                elif item.score >= 6.5:
                    item.status = "passed"
                else:
                    item.status = "needs_improvement"
                break

    def pending_checklist_topics(self) -> list[str]:
        return [item.topic for item in self.checklist if item.status == "pending"]

    def is_checklist_complete(self) -> bool:
        return bool(self.checklist) and all(item.status != "pending" for item in self.checklist)

    def checklist_summary(self) -> list[dict[str, Any]]:
        return [
            {
                "topic": item.topic,
                "status": item.status,
                "turns_spent": item.turns_spent,
                "score": item.score,
                "evidence": item.evidence,
            }
            for item in self.checklist
        ]

    def record_topic_score(self, topic: str, score: float) -> None:
        t = (topic or "").strip()
        if not t or t == "Giới thiệu":
            return
        if t not in self.covered_topics:
            self.covered_topics.append(t)
        self.topic_scores.setdefault(t, []).append(score)

    def topic_scorecard_summary(self) -> dict[str, float]:
        return {
            topic: round(sum(vals) / len(vals), 1)
            for topic, vals in self.topic_scores.items()
            if vals
        }

    def weakest_topic(self) -> str:
        summary = self.topic_scorecard_summary()
        if not summary:
            return ""
        return min(summary.items(), key=lambda kv: kv[1])[0]

    def running_avg_score(self) -> float:
        if not self.turn_scores:
            return 0.0
        return round(sum(self.turn_scores) / len(self.turn_scores), 2)

    def candidate_tier(self) -> str:
        if not self.turn_scores:
            return "unknown"
        avg = self.running_avg_score()
        if avg >= 7.0 and self.severe_red_flag_total == 0:
            return "strong"
        if avg < 4.5 or self.severe_red_flag_total >= 3:
            return "weak"
        return "average"

    def score_turn_heuristic(
        self,
        answered_question: QuestionItem | None,
        answer_text: str,
        severe_flags: list[str],
        minor_flags: list[str],
    ) -> float:
        """Chấm điểm tức thời (0ms) cho từng lượt để Interviewer tự quyết định đào sâu hay kết thúc."""
        text = (answer_text or "").strip()
        words = text.split()
        score = 5.0

        if answered_question is not None and answered_question.keywords:
            lowered = text.lower()
            hits = sum(1 for kw in answered_question.keywords if kw.lower() in lowered)
            cov = hits / len(answered_question.keywords)
            score += min(2.5, cov * 3.2)
        elif len(words) >= 25:
            score += 1.0

        if len(words) >= 40:
            score += 0.6
        elif len(words) < 12:
            score -= 1.2

        depth_hits = len(_DEPTH_SIGNALS.findall(text))
        score += min(1.4, depth_hits * 0.45)

        score -= len(severe_flags) * 2.2
        score -= len(minor_flags) * 0.8
        if len(severe_flags) >= 2:
            score = min(score, 3.5)
        elif len(severe_flags) == 1:
            score = min(score, 4.8)

        return round(max(1.0, min(9.5, score)), 1)

    def next_planned_question(self) -> QuestionItem | None:
        for q in self.planned_questions:
            if q.id not in self.asked_question_ids:
                return q
        return None

    def advance_question(self) -> QuestionItem | None:
        nxt = self.next_planned_question()
        if nxt is not None:
            self.asked_question_ids.add(nxt.id)
            self.current_question = nxt
            self.current_followups = 0
        else:
            self.current_question = None
            self.current_followups = 0
        return nxt

    def update_notes(self, answered_question: QuestionItem | None, answer_text: str) -> None:
        """Cập nhật ghi chú điểm mạnh và lỗ hổng (Episodic Memory) dựa trên mức độ bao phủ từ khóa câu hỏi."""
        if answered_question is None or not (answer_text or "").strip():
            return
        lowered = answer_text.lower()
        hits = [kw for kw in answered_question.keywords if kw.lower() in lowered]
        missing = [kw for kw in answered_question.keywords if kw.lower() not in lowered]
        word_count = len(answer_text.split())

        if hits and word_count >= 18:
            note = f"{answered_question.topic}: nắm được {', '.join(hits[:3])}"
            if note not in self.notes_strengths:
                self.notes_strengths.append(note)
        if not hits or word_count < 18:
            gap_terms = ", ".join(missing[:3]) if missing else answered_question.topic
            note = f"{answered_question.topic}: trả lời ngắn/thiếu ý ({gap_terms})"
            if note not in self.notes_gaps:
                self.notes_gaps.append(note)

    def summary_for_prompt(self, max_recent_turns: int = 6) -> str:
        parts: list[str] = []
        if len(self.turns) > max_recent_turns:
            earlier = self.turns[:-max_recent_turns]
            topics = [t.topic or "General" for t in earlier]
            spoken = [t.wpm for t in earlier if t.duration_sec > 0]
            speed = f", tốc độ nói trung bình {sum(spoken)/len(spoken):.1f} WPM" if spoken else ""
            parts.append(
                f"Tóm tắt {len(earlier)} lượt trước đó: đã hỏi các chủ đề {', '.join(dict.fromkeys(topics))}{speed}."
            )
        if self.notes_strengths:
            parts.append("Điểm mạnh đã ghi nhận: " + "; ".join(self.notes_strengths[-4:]) + ".")
        if self.notes_gaps:
            parts.append("Lỗ hổng cần đào sâu: " + "; ".join(self.notes_gaps[-4:]) + ".")
        return " ".join(parts)
