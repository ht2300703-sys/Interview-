import copy
import re
import time
from typing import Any
import requests

from src.agents.analyzer import CVJDAnalysis
from src.agents.memory import InterviewMemory, TurnRecord
from src.audio.post_correction import _apply_phonetic_it_map
from src.config import ENABLE_ADAPTIVE_QUESTIONING, OLLAMA_BASE_URL, OLLAMA_MODEL
from src.rag.retriever import QuestionItem, extract_tech_keywords

SYSTEM_PROMPT = """Bạn là một Senior Technical Interviewer sắc sảo, phỏng vấn chuyên sâu bằng tiếng Việt (giữ nguyên thuật ngữ IT tiếng Anh).

Nguyên tắc phản hồi (câu trả lời sẽ được đọc qua TTS):
1. Viết 3–5 câu ngắn gọn, tự nhiên như nói chuyện; KHÔNG dùng markdown, dấu sao hay gạch đầu dòng.
2. PHẢN BIỆN KỸ THUẬT thay vì chỉ tóm tắt: chỉ ra cụ thể 1 điểm ứng viên nêu đúng và 1 lỗ hổng, rủi ro hoặc trade-off thực tế (độ trễ, mở rộng, lỗi hệ thống, bảo mật). KHÔNG mở đầu lặp kiểu "Rất tốt, bạn đã đưa ra..." hay "Bạn đã đưa ra...".
3. Chỉ đặt DUY NHẤT 1 câu hỏi mỗi lượt (tối đa 1 dấu "?"), ưu tiên câu hỏi tình huống/edge case/trade-off. KHÔNG dùng mẫu câu lựa chọn "Hay bạn muốn...".
4. Khi chỉ dẫn hệ thống yêu cầu chuyển sang câu hỏi mới, BẮT BUỘC đặt đúng câu hỏi mới đó; KHÔNG tự bịa thuật ngữ ngoài câu hỏi và lời ứng viên.
"""

_CLOSING_PHRASES = (
    "xin hết",
    "hết phần trình bày",
    "dừng ở đây",
    "kết thúc buổi phỏng vấn",
    "kết thúc phỏng vấn",
    "em hết rồi",
    "không còn gì thêm",
    "cảm ơn anh chị đã lắng nghe",
)

_CLOSING_REPLY = (
    "Cảm ơn bạn đã hoàn thành phần trình bày hôm nay. Mình đã ghi nhận đầy đủ các giải pháp và câu trả lời của bạn, "
    "bạn có thể bấm nút Đánh giá kết thúc để xem báo cáo Rubric chi tiết nhé."
)


def _is_closing_intent(text: str) -> bool:
    lowered = (text or "").lower()
    return any(p in lowered for p in _CLOSING_PHRASES)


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
        retriever: Any = None,
        adaptive_questioning: bool | None = None,
    ):
        self.memory = memory if memory is not None else InterviewMemory(role_topic=role_topic)
        self._retriever = retriever
        self.adaptive_questioning = (
            ENABLE_ADAPTIVE_QUESTIONING if adaptive_questioning is None else bool(adaptive_questioning)
        )
        if not self.memory.history:
            self._init_system_prompt()

    def __deepcopy__(self, memo: dict[int, Any]) -> "InterviewerAgent":
        # Giữ nguyên tham chiếu _retriever (read-only) để deepcopy trong Gradio State không nhân bản embedder
        return InterviewerAgent(
            role_topic=self.memory.role_topic,
            memory=copy.deepcopy(self.memory, memo),
            retriever=self._retriever,
            adaptive_questioning=self.adaptive_questioning,
        )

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

    def add_assistant_message(self, content: str) -> None:
        """Ghi nhận lời chào hoặc câu hỏi khởi đầu vào lịch sử hội thoại của LLM."""
        clean = (content or "").strip()
        if clean:
            self.memory.history.append({"role": "assistant", "content": clean})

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
        answered_question: QuestionItem | None = None,
    ) -> None:
        q_ref = answered_question if answered_question is not None else self.memory.current_question
        self.memory.turns.append(
            TurnRecord(
                question=question,
                answer_raw=answer_raw,
                answer_corrected=answer_corrected,
                wpm=wpm,
                filler_count=filler_count,
                duration_sec=duration_sec,
                pause_ratio=pause_ratio,
                topic=topic or (q_ref.topic if q_ref else ""),
                is_followup=is_followup,
                question_id=question_id or (q_ref.id if q_ref else ""),
            )
        )
        self.memory.update_notes(q_ref, answer_corrected)

    def _normalize_for_match(self, text: str, extra_terms: list[str] | None = None) -> str:
        ctx_parts = [self.memory.role_topic]
        if extra_terms:
            ctx_parts.extend(extra_terms)
        return _apply_phonetic_it_map(text or "", ", ".join(ctx_parts))

    def _should_followup(self, user_text: str) -> bool:
        if self.memory.current_question is None or self.memory.current_followups >= 1:
            return False
        words = user_text.split()
        if len(words) < 25:
            return True
        norm = self._normalize_for_match(user_text, self.memory.current_question.keywords).lower()
        kws = self.memory.current_question.keywords
        if not kws:
            return False
        hits = sum(1 for kw in kws if kw.lower() in norm)
        return (hits / len(kws)) < 0.35

    def _select_next_question(self, user_text: str) -> QuestionItem | None:
        """Ưu tiên câu hỏi khớp công nghệ ứng viên vừa nhắc (Dynamic RAG), dự phòng theo planned_questions."""
        unasked = [q for q in self.memory.planned_questions if q.id not in self.memory.asked_question_ids]
        cv_terms = list(self.memory.analysis.tech_keywords) if self.memory.analysis else []
        norm = self._normalize_for_match(user_text, cv_terms)
        norm_lower = norm.lower()
        mentioned = [kw.lower() for kw in extract_tech_keywords(norm)]
        for term in cv_terms:
            t_low = term.strip().lower()
            if t_low and t_low in norm_lower and t_low not in mentioned:
                mentioned.append(t_low)

        if mentioned and unasked:
            best_q = None
            best_overlap = 0
            for q in unasked:
                q_terms = {kw.lower() for kw in q.keywords} | {q.topic.lower()}
                overlap = sum(1 for m in mentioned if any(m in t or t in m for t in q_terms))
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_q = q
            if best_q is not None:
                return best_q

        if mentioned and self._retriever is not None:
            candidates = self._retriever.retrieve(" ".join(mentioned), top_k=4, mode="bm25")
            for cand in candidates:
                if cand.id not in self.memory.asked_question_ids:
                    q_terms = {kw.lower() for kw in cand.keywords} | {cand.topic.lower()}
                    if any(any(m in t or t in m for t in q_terms) for m in mentioned):
                        return cand

        return unasked[0] if unasked else None

    def _build_request_messages(self, user_content: str, guidance: str = "") -> list[dict[str, str]]:
        system_msg = self.memory.history[0] if self.memory.history else {"role": "system", "content": SYSTEM_PROMPT}
        recent_msgs = self.memory.history[1:][-6:]  # Giữ tối đa 3 cặp hội thoại gần nhất để giảm Context Anchoring trên model nhỏ
        summary = self.memory.summary_for_prompt(max_recent_turns=6)
        msgs = [system_msg]
        if summary:
            msgs.append({"role": "system", "content": summary})
        msgs.extend(recent_msgs)
        msgs.append({"role": "user", "content": user_content})
        if guidance:
            msgs.append({"role": "system", "content": guidance})
        return msgs

    def respond(self, user_text: str) -> tuple[str, float]:
        t0 = time.perf_counter()

        # Trả thẳng câu kết thúc bằng Python để tránh model nhỏ bỏ sót tín hiệu dừng trong câu trả lời dài
        if _is_closing_intent(user_text):
            self.memory.current_question = None
            self.memory.current_followups = 0
            self.memory.history.append({"role": "user", "content": user_text})
            self.memory.history.append({"role": "assistant", "content": _CLOSING_REPLY})
            return _CLOSING_REPLY, round(time.perf_counter() - t0, 2)

        answered_q = self.memory.current_question
        do_followup = self._should_followup(user_text)
        next_q = None if do_followup else self._select_next_question(user_text)

        if do_followup and answered_q is not None:
            pts = "; ".join(answered_q.expected_points[:3])
            guidance = (
                f"Tiêu chí đối chiếu cho câu ứng viên VỪA trả lời ({answered_q.topic}): {pts}. "
                "Bước 1: Nêu thẳng 1 ý ứng viên làm tốt và 1 điểm còn thiếu hoặc rủi ro/trade-off (KHÔNG mở đầu 'Rất tốt, bạn đã đưa ra...'). "
                "Bước 2: Đặt DUY NHẤT 1 câu hỏi tình huống/edge case xoáy sâu vào điểm còn thiếu đó (ví dụ khi hệ thống quá tải, lỗi hoặc dữ liệu nhiễu)."
            )
        elif next_q is not None:
            if answered_q is not None:
                ref_pts = "; ".join(answered_q.expected_points[:2])
                critique_hint = (
                    f"Tiêu chí đối chiếu cho câu VỪA trả lời ({answered_q.topic}): {ref_pts}. "
                    "Bước 1: Phản biện ngắn 1–2 câu nêu rõ 1 điểm mạnh và 1 giới hạn/rủi ro cần lưu ý trong câu trả lời vừa rồi "
                    "(KHÔNG gán ý của câu hỏi mới cho ứng viên, KHÔNG mở đầu 'Rất tốt, bạn đã đưa ra...'). "
                )
            else:
                critique_hint = (
                    "Bước 1: Ghi nhận ngắn gọn 1 câu về dự án hoặc hướng nghiên cứu ứng viên vừa giới thiệu "
                    "(không dùng câu mở đầu sáo rỗng 'Rất tốt, bạn đã đưa ra...'). "
                )
            if self.adaptive_questioning:
                core_kws = ", ".join(next_q.keywords[:4]) or next_q.topic
                pivot_step = (
                    f"Bước 2: Dựa trên khung câu hỏi ({next_q.topic}/{next_q.difficulty}): \"{next_q.question}\" "
                    f"(từ khóa cốt lõi cần giữ: {core_kws}), hãy viết lại thành DUY NHẤT 1 câu hỏi tình huống "
                    "gắn trực tiếp với dự án hoặc hệ thống ứng viên vừa chia sẻ."
                )
            else:
                pivot_step = (
                    f"Bước 2: BẮT BUỘC chuyển sang hỏi DUY NHẤT câu hỏi kỹ thuật sau ({next_q.topic}/{next_q.difficulty}): {next_q.question}"
                )
            guidance = f"{critique_hint}{pivot_step}"
        else:
            guidance = (
                "Phản biện ngắn gọn 1 điểm mạnh và 1 điểm có thể tối ưu trong câu trả lời vừa rồi, "
                "rồi hỏi xem ứng viên còn câu hỏi nào không để kết thúc buổi phỏng vấn."
            )

        req_messages = self._build_request_messages(user_text, guidance=guidance)

        try:
            resp = requests.post(
                f"{OLLAMA_BASE_URL}/api/chat",
                json={
                    "model": OLLAMA_MODEL,
                    "messages": req_messages,
                    "stream": False,
                    "options": {"temperature": 0.6, "num_predict": 240},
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
