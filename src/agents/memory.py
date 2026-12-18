from dataclasses import dataclass, field
from typing import Any

from src.rag.retriever import QuestionItem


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


@dataclass
class InterviewMemory:
    """Short-term + Episodic Memory lưu trạng thái buổi phỏng vấn (copy.deepcopy-safe cho gr.State)."""
    role_topic: str = "AI Engineer (RAG, LLM, Python)"
    analysis: Any = None
    planned_questions: list[QuestionItem] = field(default_factory=list)
    asked_question_ids: set[str] = field(default_factory=set)
    current_question: QuestionItem | None = None
    current_followups: int = 0
    turns: list[TurnRecord] = field(default_factory=list)
    history: list[dict[str, str]] = field(default_factory=list)
    notes_strengths: list[str] = field(default_factory=list)
    notes_gaps: list[str] = field(default_factory=list)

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

    def summary_for_prompt(self, max_recent_turns: int = 6) -> str:
        if len(self.turns) <= max_recent_turns:
            return ""
        earlier = self.turns[:-max_recent_turns]
        topics = [t.topic or "General" for t in earlier]
        avg_wpm = round(sum(t.wpm for t in earlier) / len(earlier), 1)
        return (
            f"Tóm tắt {len(earlier)} lượt trước đó: đã hỏi các chủ đề {', '.join(dict.fromkeys(topics))}, "
            f"tốc độ nói trung bình {avg_wpm} WPM."
        )
