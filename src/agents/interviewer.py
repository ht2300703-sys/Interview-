import re
import time
import requests

from src.agents.analyzer import CVJDAnalysis
from src.agents.memory import InterviewMemory, TurnRecord
from src.config import OLLAMA_BASE_URL, OLLAMA_MODEL
from src.rag.retriever import QuestionItem

SYSTEM_PROMPT = """Bạn là một Senior Technical Interviewer chuyên nghiệp, thân thiện nhưng sắc sảo.
Nhiệm vụ của bạn là phỏng vấn ứng viên bằng tiếng Việt (giữ nguyên thuật ngữ IT tiếng Anh).

Nguyên tắc phản hồi (vì câu trả lời sẽ được đọc thành tiếng qua TTS):
1. Trả lời ngắn gọn, tự nhiên như đang nói chuyện (3–5 câu, KHÔNG dùng markdown, dấu sao hay gạch đầu dòng).
2. Nhận xét nhanh 1 câu về ý trả lời vừa rồi của ứng viên (đúng hay còn thiếu ý nào).
3. Nếu có gợi ý hỏi xoáy sâu, hãy đặt 1 câu hỏi follow-up vào ý còn thiếu; nếu có gợi ý câu hỏi mới, hãy chuyển tự nhiên sang câu hỏi đó.
"""


class OllamaConnectionError(RuntimeError):
    """Lỗi kết nối hoặc phản hồi bất thường từ Ollama local server."""


def _clean_reply_for_voice(text: str) -> str:
    cleaned = re.sub(r"[*_`#>]+", "", text or "")
    cleaned = re.sub(r"^\s*[-•]\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


class InterviewerAgent:
    def __init__(
        self,
        role_topic: str = "AI Engineer (RAG, LLM, Python)",
        memory: InterviewMemory | None = None,
    ):
        self.memory = memory if memory is not None else InterviewMemory(role_topic=role_topic)
        if not self.memory.history:
            self._init_system_prompt()

    def _init_system_prompt(self) -> None:
        extra = ""
        if self.memory.analysis:
            gaps = ", ".join(self.memory.analysis.skill_gaps) or "Không rõ"
            extra += f"\nTóm tắt ứng viên: {self.memory.analysis.candidate_summary}\nSkill gaps cần khai thác: {gaps}"
        self.memory.history = [
            {
                "role": "system",
                "content": f"{SYSTEM_PROMPT}\nVị trí phỏng vấn: {self.memory.role_topic}.{extra}",
            }
        ]

    def reset(
        self,
        role_topic: str | None = None,
        analysis: CVJDAnalysis | None = None,
        planned_questions: list[QuestionItem] | None = None,
    ) -> None:
        self.memory = InterviewMemory(
            role_topic=role_topic or self.memory.role_topic,
            analysis=analysis,
            planned_questions=planned_questions or [],
        )
        self._init_system_prompt()

    def record_turn(
        self,
        question: str,
        answer_raw: str,
        answer_corrected: str,
        wpm: float,
        filler_count: int,
        duration_sec: float,
        pause_ratio: float = 0.0,
        topic: str = "",
        is_followup: bool = False,
        question_id: str = "",
    ) -> None:
        self.memory.turns.append(
            TurnRecord(
                question=question,
                answer_raw=answer_raw,
                answer_corrected=answer_corrected,
                wpm=wpm,
                filler_count=filler_count,
                duration_sec=duration_sec,
                pause_ratio=pause_ratio,
                topic=topic or (self.memory.current_question.topic if self.memory.current_question else ""),
                is_followup=is_followup,
                question_id=question_id or (self.memory.current_question.id if self.memory.current_question else ""),
            )
        )

    def _should_followup(self, user_text: str) -> bool:
        if self.memory.current_question is None or self.memory.current_followups >= 1:
            return False
        words = user_text.split()
        if len(words) < 22:
            return True
        lowered = user_text.lower()
        hits = sum(1 for kw in self.memory.current_question.keywords if kw.lower() in lowered)
        return hits == 0

    def _build_request_messages(self, user_content: str) -> list[dict[str, str]]:
        system_msg = self.memory.history[0] if self.memory.history else {"role": "system", "content": SYSTEM_PROMPT}
        recent_msgs = self.memory.history[1:][-12:]  # Giữ tối đa 6 cặp hội thoại gần nhất tránh Context Rot
        summary = self.memory.summary_for_prompt(max_recent_turns=6)
        msgs = [system_msg]
        if summary:
            msgs.append({"role": "system", "content": summary})
        msgs.extend(recent_msgs)
        msgs.append({"role": "user", "content": user_content})
        return msgs

    def respond(self, user_text: str) -> tuple[str, float]:
        t0 = time.perf_counter()

        do_followup = self._should_followup(user_text)
        next_q = None if do_followup else self.memory.next_planned_question()

        guidance = ""
        if do_followup and self.memory.current_question is not None:
            pts = ", ".join(self.memory.current_question.expected_points[:2])
            guidance = f"\n[Gợi ý hỏi xoáy sâu thêm về chủ đề {self.memory.current_question.topic} — ý còn thiếu: {pts}]"
        elif next_q is not None:
            pts = ", ".join(next_q.expected_points[:2])
            guidance = (
                f"\n[Gợi ý câu hỏi tiếp theo từ RAG 2.0 - Topic {next_q.topic}/{next_q.difficulty}]: "
                f"{next_q.question} (Ý cần có: {pts})"
            )
        else:
            guidance = "\n[Đã hoàn thành các câu hỏi chính. Hãy nhận xét ngắn và hỏi xem ứng viên còn câu hỏi nào không để kết thúc buổi phỏng vấn.]"

        req_messages = self._build_request_messages(f"{user_text}{guidance}")

        try:
            resp = requests.post(
                f"{OLLAMA_BASE_URL}/api/chat",
                json={
                    "model": OLLAMA_MODEL,
                    "messages": req_messages,
                    "stream": False,
                    "options": {"temperature": 0.6, "num_predict": 160},
                },
                timeout=120,
            )
            resp.raise_for_status()
            reply = _clean_reply_for_voice(resp.json()["message"]["content"])
            if not reply:
                raise OllamaConnectionError("Ollama trả về phản hồi rỗng.")
        except OllamaConnectionError:
            raise
        except Exception as exc:
            raise OllamaConnectionError(
                f"Không kết nối được tới Ollama local ({OLLAMA_BASE_URL}, model {OLLAMA_MODEL}). "
                f"Hãy kiểm tra dịch vụ `ollama serve`. Chi tiết: {exc}"
            ) from exc

        # Atomic state update: chỉ cập nhật memory SAU KHI Ollama phản hồi thành công
        if do_followup:
            self.memory.current_followups += 1
        elif next_q is not None:
            self.memory.asked_question_ids.add(next_q.id)
            self.memory.current_question = next_q
            self.memory.current_followups = 0
        else:
            self.memory.current_question = None

        self.memory.history.append({"role": "user", "content": user_text})
        self.memory.history.append({"role": "assistant", "content": reply})

        latency = round(time.perf_counter() - t0, 2)
        return reply, latency


__all__ = ["InterviewerAgent", "InterviewMemory", "TurnRecord", "OllamaConnectionError"]
