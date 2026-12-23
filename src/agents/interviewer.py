import copy
import re
import time
from typing import Any
import requests

from src.agents.analyzer import CVJDAnalysis
from src.agents.memory import (
    InterviewMemory,
    TurnRecord,
    get_level_profile,
    infer_candidate_level,
    normalize_candidate_level,
)
from src.audio.post_correction import _apply_phonetic_it_map
from src.config import (
    ENABLE_ADAPTIVE_QUESTIONING,
    INTERVIEW_EARLY_STOP_TURNS,
    INTERVIEW_MAX_TURNS,
    INTERVIEW_MIN_TURNS,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
)
from src.rag.retriever import QuestionItem, extract_tech_keywords, get_role_allowed_topics

SYSTEM_PROMPT = """Bạn là một Tech Lead đang phỏng vấn kỹ thuật trực tiếp bằng tiếng Việt (giữ nguyên thuật ngữ IT tiếng Anh).

Nguyên tắc BẮT BUỘC để nói chuyện tự nhiên như người phỏng vấn thật:
1. NGẮN GỌN NHƯ NÓI CHUYỆN THẬT: Chỉ viết đúng 2–3 câu ngắn (tổng 30–55 từ), KHÔNG dùng markdown, dấu sao hay gạch đầu dòng.
2. CẤM TUYỆT ĐỐI GIẢNG BÀI HAY LỘ ĐÁP ÁN: KHÔNG tự giải thích lý thuyết, KHÔNG tự nêu giải pháp hộ ứng viên (như "để giải quyết bạn có thể dùng..."). Nhiệm vụ của bạn là HỎI để ứng viên tự suy nghĩ.
3. CẤM MỞ ĐẦU SÁO RỖNG: KHÔNG mở đầu bằng "Tất nhiên", "Hãy tưởng tượng", "Rất tốt, bạn đã đưa ra...", "Đó là một dự án rất thú vị".
4. Cách trả lời chuẩn: Câu 1 ghi nhận hoặc phản biện ngắn (1 câu) vào đúng ý ứng viên vừa nói; Câu 2 đặt DUY NHẤT 1 câu hỏi sắc sảo, trực diện (chỉ 1 dấu "?").
5. Nếu ứng viên có lỗi phiên âm ASR nhẹ, tự hiểu theo ngữ cảnh và KHÔNG lặp lại cụm lỗi.
"""

_FREEFORM_AXES = [
    ("Kiến trúc & Quản lý State", "thiết kế kiến trúc tổng thể, luồng dữ liệu hoặc quản lý state trong ứng dụng"),
    ("Lưu trữ & Đồng bộ dữ liệu", "lưu trữ dữ liệu cục bộ/database, caching, đồng bộ offline hoặc tránh trùng lặp dữ liệu"),
    ("API, Bảo mật & Tích hợp", "giao tiếp API/mạng, xử lý xác thực, bảo mật dữ liệu người dùng hoặc thông báo đẩy"),
    ("Hiệu năng & Xử lý sự cố", "tối ưu hiệu năng (FPS/RAM/độ trễ), xử lý lỗi mạng, crash hoặc giới hạn thiết bị"),
]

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

_CORRECTION_PHRASES = (
    "không phải",
    "ý của tôi là",
    "ý tôi là",
    "ý của em là",
    "ý em là",
    "mình nói là",
    "tôi nói là",
    "em nói là",
    "nhầm rồi",
    "nghe nhầm",
    "hiểu nhầm",
)


def _is_correction_intent(text: str) -> bool:
    lowered = (text or "").lower().strip()
    if len(lowered.split()) > 30:
        return False
    return any(p in lowered for p in _CORRECTION_PHRASES)

_CLOSING_REPLY = (
    "Cảm ơn bạn đã hoàn thành buổi phỏng vấn hôm nay. Mình đã ghi nhận đầy đủ các câu trả lời và đánh giá từng mảng năng lực của bạn, "
    "bạn có thể bấm nút Đánh giá kết thúc để xem báo cáo Rubric chi tiết nhé."
)
_WRAP_UP_PROMPT_REPLY = (
    "Phần trao đổi kỹ thuật hôm nay đến đây là đủ tín hiệu rồi, cảm ơn bạn đã chia sẻ rất thẳng thắn. "
    "Trước khi kết thúc buổi phỏng vấn, bạn có câu hỏi nào muốn hỏi thêm về team hoặc vị trí này không?"
)
_UNSET = object()

_COLLECTIVE_WE_RE = re.compile(r"\b(?:tụi\s*em|bên\s*em|nhóm\s*em|team\s*em|chúng\s*em)\b", flags=re.IGNORECASE)
_PERSONAL_OWNERSHIP_RE = re.compile(
    r"\b(?:em\s+trực\s+tiếp|cá\s+nhân\s+em|em\s+tự\s+(?:thiết\s+kế|xây|viết|làm)|em\s+chịu\s+trách\s+nhiệm)\b",
    flags=re.IGNORECASE,
)


def _uses_collective_we(text: str) -> bool:
    src = text or ""
    return bool(_COLLECTIVE_WE_RE.search(src)) and not bool(_PERSONAL_OWNERSHIP_RE.search(src))


def _strip_questions_for_critique(text: str) -> str:
    """Giữ lại chỉ phần nhận xét/chuyển ý (bỏ mọi câu hỏi sinh thừa) để ghép chính xác next_q.question."""
    cleaned = re.sub(r"[*_`#>]+", "", text or "")
    cleaned = re.sub(r"^\s*[-•]\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    non_questions = [p.strip() for p in parts if p.strip() and not p.strip().endswith("?")]
    critique = " ".join(non_questions[:2]).strip()
    if critique and critique[-1] not in ".!":
        critique += "."
    return critique


def _is_closing_intent(text: str) -> bool:
    lowered = (text or "").lower()
    return any(p in lowered for p in _CLOSING_PHRASES)


class OllamaConnectionError(RuntimeError):
    """Lỗi kết nối hoặc phản hồi bất thường từ Ollama local server."""


# (regex_pattern, description, is_severe, domain: "ai" | "any")
_RED_FLAG_RULES: list[tuple[str, str, bool, str]] = [
    (
        r"(?:ri\s*ắc|rì\s*ác|react).*(?:giao\s*diện|ui|nút\s*bấm|facebook|phây\s*búc)",
        "Nhầm lẫn ReAct (Reasoning + Acting trong AI Agent) với thư viện làm giao diện UI (React)",
        True,
        "ai",
    ),
    (
        r"(?:vòng\s*lặp\s*(?:while\s*true|oai\s*tru)|while\s*true).*(?:không.*giới\s*hạn|tới\s*khi\s*nào)",
        "Dùng vòng lặp while True gọi tool không có max_steps/timeout dễ gây treo và tốn token vô hạn",
        True,
        "ai",
    ),
    (
        r"(?:api\s*key.*(?:public|github|file\s*code)|(?:gán|gắn|hard\s*code).*api\s*key)",
        "Hardcode API key trong mã nguồn / đẩy public lên GitHub (rò rỉ khóa bảo mật nghiêm trọng)",
        True,
        "any",
    ),
    (
        r"(?:không.*(?:ẩn\s*danh|mã\s*hóa|lọc\s*pii)|gửi\s*nguyên\s*văn.*(?:tên|trầm\s*cảm|bệnh\s*án|học\s*sinh))",
        "Gửi trực tiếp dữ liệu nhạy cảm/PII lên API ngoài mà không ẩn danh hay mã hóa",
        True,
        "any",
    ),
    (
        r"(?:(?:chưa|không).*(?:guardrails|prompt\s*injection)|khuyên\s*bạn\s*ấy\s*vui\s*lên)",
        "Thiếu Guardrails chống Prompt Injection và cơ chế phát hiện rủi ro/tự hại",
        True,
        "ai",
    ),
    (
        r"(?:global\s*list|chung\s*một.*(?:list|file)|file\s*(?:tếch|txt)\s*duy\s*nhất|trả\s*nhầm.*(?:người|đứa\s*kia))",
        "Lưu trạng thái phiên chung trong global list / 1 file txt gây rò rỉ dữ liệu giữa các người dùng",
        True,
        "any",
    ),
    (
        r"(?:try\s*except\s*pass|sleep\s*(?:năm|mười|\d+)\s*giây|mua\s*thêm\s*ổ\s*cứng)",
        "Xử lý quá tải/lỗi bằng try-except pass, sleep cứng hoặc giải pháp mở rộng sai bản chất",
        True,
        "any",
    ),
    (
        r"(?:không\s*(?:có\s*)?chunking|nhét\s*thẳng.*(?:prompt|pờ\s*rom)|đọc\s*nguyên.*pdf)",
        "Không dùng chunking/Vector DB mà đưa toàn bộ tài liệu lớn thẳng vào prompt",
        True,
        "ai",
    ),
    (
        r"(?:không\s*biết.*(?:ragas|metric|mét\s*trích)|không\s*kiểm\s*tra\s*hallucination|chat\s*thử\s*(?:hai|ba|vài)\s*câu)",
        "Không có bộ chỉ số đánh giá định lượng (RAGAS/Faithfulness) và không kiểm soát hallucination",
        True,
        "ai",
    ),
    (
        r"(?:redis\s+là.*(?:sql|mysql)|postgresql\s+(?:là\s*)?dùng\s*để\s*lưu\s*ảnh)",
        "Nhầm lẫn kiến thức nền tảng giữa Redis (in-memory key-value) và PostgreSQL (RDBMS)",
        True,
        "any",
    ),
    (
        r"(?:chưa\s*(?:có\s*)?(?:xài|dùng|làm\s*tới)|kệ\s*luôn|bỏ\s*luôn|không\s*biết\s*(?:chia|cân\s*bằng|gì))",
        "Chưa nắm hoặc bỏ qua bước thiết kế kỹ thuật cần thiết",
        False,
        "any",
    ),
]


def detect_answer_red_flags(text: str, role_topic: str = "", topic: str = "") -> list[tuple[str, bool]]:
    """Phát hiện nhanh lỗ hổng kỹ thuật/bảo mật nghiêm trọng (is_severe=True), có lọc ngữ cảnh ngành."""
    ctx_scope = f"{role_topic} {topic}".lower()
    is_non_ai_role = bool(ctx_scope.strip()) and not bool(
        re.search(r"\b(ai|ml|llm|rag|agent|nlp|prompt|data|speech|machine learning)\b", ctx_scope)
    )
    norm_ctx = f"{role_topic}, {topic}, Redis, PostgreSQL, API, GitHub, PII, PDF, SQL, MySQL"
    if not is_non_ai_role:
        norm_ctx += ", Guardrails, RAGAS"
    norm = _apply_phonetic_it_map(text or "", norm_ctx)
    lowered = norm.lower()
    found: list[tuple[str, bool]] = []
    for pattern, desc, is_severe, domain in _RED_FLAG_RULES:
        if domain == "ai" and is_non_ai_role:
            continue
        if re.search(pattern, lowered):
            found.append((desc, is_severe))
    return found


def _clean_reply_for_voice(text: str) -> str:
    cleaned = re.sub(r"[*_`#>]+", "", text or "")
    cleaned = re.sub(r"^\s*[-•]\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    # Chặn cứng lỗi model 3B nhồi 2-3 câu hỏi hoặc nối thêm "Hay bạn muốn..." sau dấu '?' đầu tiên
    q_pos = cleaned.find("?")
    if q_pos != -1:
        cleaned = cleaned[: q_pos + 1].strip()
    return cleaned


class InterviewerAgent:
    def __init__(
        self,
        role_topic: str = "AI Engineer (RAG, LLM, Python)",
        memory: InterviewMemory | None = None,
        retriever: Any = None,
        adaptive_questioning: bool | None = None,
        min_turns: int = INTERVIEW_MIN_TURNS,
        max_turns: int = INTERVIEW_MAX_TURNS,
        early_stop_turns: int = INTERVIEW_EARLY_STOP_TURNS,
        candidate_level: str = "auto",
    ):
        norm_lvl = normalize_candidate_level(candidate_level)
        if memory is None:
            inferred = infer_candidate_level(role_topic) if norm_lvl == "auto" else norm_lvl
            self.memory = InterviewMemory(role_topic=role_topic, candidate_level=inferred or "auto")
        else:
            self.memory = memory
        self._retriever = retriever
        self.adaptive_questioning = (
            ENABLE_ADAPTIVE_QUESTIONING if adaptive_questioning is None else bool(adaptive_questioning)
        )
        self.min_turns = max(2, int(min_turns))
        self.max_turns = max(self.min_turns, int(max_turns))
        self.early_stop_turns = max(3, min(self.min_turns, int(early_stop_turns)))
        self._last_turn_score: float = 0.0
        self._last_red_flag_count: int = 0
        if not self.memory.history:
            self._init_system_prompt()

    def __deepcopy__(self, memo: dict[int, Any]) -> "InterviewerAgent":
        # Giữ nguyên tham chiếu _retriever (read-only) để deepcopy trong Gradio State không nhân bản embedder
        return InterviewerAgent(
            role_topic=self.memory.role_topic,
            memory=copy.deepcopy(self.memory, memo),
            retriever=self._retriever,
            adaptive_questioning=self.adaptive_questioning,
            min_turns=self.min_turns,
            max_turns=self.max_turns,
            early_stop_turns=self.early_stop_turns,
            candidate_level=self.memory.candidate_level,
        )

    def _init_system_prompt(self) -> None:
        extra = ""
        if self.memory.candidate_level != "auto":
            _, profile = get_level_profile(self.memory.candidate_level)
            extra += f"\nCấp độ ứng viên: {profile['label']}.\nĐịnh hướng độ sâu: {profile['interviewer_instruction']}"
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
        candidate_level: str | None = None,
    ) -> None:
        role = role_topic or self.memory.role_topic
        raw_lvl = candidate_level if candidate_level is not None else self.memory.candidate_level
        norm_lvl = normalize_candidate_level(raw_lvl)
        if norm_lvl == "auto":
            probe_txt = f"{role} {analysis.candidate_summary if analysis else ''}"
            norm_lvl = infer_candidate_level(probe_txt) or "auto"
        self.memory = InterviewMemory(
            role_topic=role,
            candidate_level=norm_lvl,
            analysis=analysis,
            planned_questions=planned_questions or [],
        )
        self.memory.init_checklist(max_items=4)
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
        answered_question: Any = _UNSET,
    ) -> None:
        q_ref = self.memory.current_question if answered_question is _UNSET else answered_question
        resolved_topic = topic or (q_ref.topic if q_ref else ("Giới thiệu" if len(self.memory.turns) == 0 else ""))
        self.memory.turns.append(
            TurnRecord(
                question=question,
                answer_raw=answer_raw,
                answer_corrected=answer_corrected,
                wpm=wpm,
                filler_count=filler_count,
                duration_sec=duration_sec,
                pause_ratio=pause_ratio,
                topic=resolved_topic,
                is_followup=is_followup,
                question_id=question_id or (q_ref.id if q_ref else ""),
                turn_score=self._last_turn_score,
                red_flag_count=self._last_red_flag_count,
            )
        )
        self.memory.update_notes(q_ref, answer_corrected)

    def _normalize_for_match(self, text: str, extra_terms: list[str] | None = None) -> str:
        ctx_parts = [self.memory.role_topic]
        if extra_terms:
            ctx_parts.extend(extra_terms)
        return _apply_phonetic_it_map(text or "", ", ".join(ctx_parts))

    def _should_followup(self, user_text: str, turn_score: float = 0.0, severe_count: int = 0) -> bool:
        """Quyết định Follow-up có kiểm soát: tối đa 1 lượt follow-up/chủ đề để KHÔNG kẹt mãi ở 1 chủ đề."""
        if self.memory.current_question is None:
            return False
        depth = self.memory.ladder_depth
        # Chạm trần 1 lượt follow-up (tối đa 2 lượt trên 1 chủ đề) -> BẮT BUỘC chuyển sang chủ đề mới trong Checklist
        if depth >= 1:
            return False
        # Nếu đã trả lời rõ ràng, đủ ý (score >= 6.5, không lỗi nghiêm trọng, >= 22 từ) -> đạt Checklist, chuyển chủ đề mới ngay!
        words = user_text.split()
        if severe_count == 0 and turn_score >= 6.5 and len(words) >= 22:
            return False
        # Nếu trả lời quá ngắn hoặc thiếu nhiều từ khóa cốt lõi -> hỏi xoáy đúng 1 lần duy nhất
        if len(words) < 22:
            return True
        norm = self._normalize_for_match(user_text, self.memory.current_question.keywords).lower()
        kws = self.memory.current_question.keywords
        if not kws:
            return False
        hits = sum(1 for kw in kws if kw.lower() in norm)
        return (hits / len(kws)) < 0.35

    def _select_next_question(
        self,
        user_text: str,
        prefer_new_topic: bool = True,
        pressure_mode: bool = False,
    ) -> QuestionItem | None:
        """Chọn câu hỏi kế tiếp theo Multi-Topic Scorecard: tránh kẹt 1 chủ đề, hỗ trợ Dynamic RAG và Pressure Check."""
        unasked = [q for q in self.memory.planned_questions if q.id not in self.memory.asked_question_ids]
        covered_set = {t.lower() for t in self.memory.covered_topics}
        if self.memory.current_question is not None:
            covered_set.add(self.memory.current_question.topic.lower())

        target_lvl = self.memory.candidate_level if self.memory.candidate_level != "auto" else None
        allowed_topics = get_role_allowed_topics(self.memory.role_topic)
        diff_weights = get_level_profile(target_lvl)[1]["difficulty_weights"] if target_lvl else None

        def _diff_w(q: QuestionItem) -> float:
            return float(diff_weights.get(q.difficulty, 1.0)) if diff_weights else 1.0

        # Pha 3 (Pressure Check): ưu tiên câu khó vừa tầm (Intern/Fresher dùng Middle, còn lại dùng Senior)
        if pressure_mode:
            weak_topic = self.memory.weakest_topic()
            pressure_diff = "Middle" if target_lvl == "intern_fresher" else "Senior"
            pool = list(unasked)
            if self._retriever is not None:
                query = f"{weak_topic} {pressure_diff} incident security scale failure {self.memory.role_topic}".strip()
                for cand in self._retriever.retrieve(
                    query, top_k=12, mode="bm25", target_level=target_lvl, allowed_topics=allowed_topics
                ):
                    if cand.id not in self.memory.asked_question_ids and all(p.id != cand.id for p in pool):
                        pool.append(cand)
            if weak_topic:
                weak_target = [q for q in pool if q.topic.lower() == weak_topic.lower() and q.difficulty == pressure_diff]
                if weak_target:
                    return weak_target[0]
            any_target = [q for q in pool if q.difficulty == pressure_diff]
            if any_target:
                return any_target[0]
            if pool:
                return max(pool, key=_diff_w) if diff_weights else pool[0]
            return None

        cv_terms = list(self.memory.analysis.tech_keywords) if self.memory.analysis else []
        norm = self._normalize_for_match(user_text, cv_terms)
        norm_lower = norm.lower()
        mentioned = [kw.lower() for kw in extract_tech_keywords(norm)]
        for term in cv_terms:
            t_low = term.strip().lower()
            if t_low and t_low in norm_lower and t_low not in mentioned:
                mentioned.append(t_low)

        def _pick_from(candidates: list[QuestionItem]) -> QuestionItem | None:
            if not candidates:
                return None
            if mentioned:
                best_q = None
                best_score = 0.0
                for q in candidates:
                    q_terms = {kw.lower() for kw in q.keywords} | {q.topic.lower()}
                    overlap = sum(1 for m in mentioned if any(m in t or t in m for t in q_terms))
                    if overlap > 0:
                        score = overlap * _diff_w(q)
                        if score > best_score:
                            best_score = score
                            best_q = q
                if best_q is not None:
                    return best_q
            return max(candidates, key=_diff_w) if diff_weights else candidates[0]

        # Ưu tiên tuyệt đối các chủ đề CHƯA hoàn thành trong Competency Checklist (và khác chủ đề vừa hỏi)
        current_topic = self.memory.current_question.topic.lower() if self.memory.current_question else ""
        pending_topics = [
            t.lower()
            for t in self.memory.pending_checklist_topics()
            if t.lower() != current_topic
        ]
        if prefer_new_topic and pending_topics:
            pending_planned = [q for q in unasked if q.topic.lower() in pending_topics]
            picked = _pick_from(pending_planned)
            if picked is not None:
                return picked
            if self._retriever is not None:
                for p_topic in pending_topics:
                    cands = [
                        c
                        for c in self._retriever.retrieve(
                            f"{p_topic} {self.memory.role_topic}",
                            top_k=10,
                            mode="bm25",
                            target_level=target_lvl,
                            allowed_topics=allowed_topics,
                        )
                        if c.id not in self.memory.asked_question_ids and c.topic.lower() == p_topic
                    ]
                    if cands:
                        return _pick_from(cands)

        # Ưu tiên mảng năng lực CHƯA hỏi để phủ đủ Scorecard (tránh kẹt 4-5 lượt ở 1 chủ đề)
        if prefer_new_topic and covered_set:
            fresh_planned = [q for q in unasked if q.topic.lower() not in covered_set]
            picked = _pick_from(fresh_planned)
            if picked is not None:
                return picked
            if self._retriever is not None:
                query = " ".join(mentioned) if mentioned else self.memory.role_topic
                fresh_bank = [
                    c
                    for c in self._retriever.retrieve(
                        query, top_k=20, mode="bm25", target_level=target_lvl, allowed_topics=allowed_topics
                    )
                    if c.id not in self.memory.asked_question_ids
                    and c.topic.lower() not in covered_set
                    and (c.score > 0 or allowed_topics is not None)
                ]
                picked = _pick_from(fresh_bank)
                if picked is not None:
                    return picked

        picked = _pick_from(unasked)
        if picked is not None:
            return picked

        if self._retriever is not None:
            query = " ".join(mentioned) if mentioned else self.memory.role_topic
            for cand in self._retriever.retrieve(
                query, top_k=20, mode="bm25", target_level=target_lvl, allowed_topics=allowed_topics
            ):
                if cand.id not in self.memory.asked_question_ids and (cand.score > 0 or allowed_topics is not None):
                    return cand

        return None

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

        # Tự nhận diện cấp độ kinh nghiệm từ lượt tự giới thiệu nếu đang ở chế độ auto
        if self.memory.candidate_level == "auto":
            inferred = infer_candidate_level(user_text)
            if inferred:
                self.memory.candidate_level = inferred
                if self.memory.history and self.memory.history[0].get("role") == "system":
                    _, prof = get_level_profile(inferred)
                    self.memory.history[0]["content"] += (
                        f"\nCấp độ ứng viên (tự nhận diện): {prof['label']}.\n"
                        f"Định hướng độ sâu: {prof['interviewer_instruction']}"
                    )

        answered_q = self.memory.current_question
        turn_idx = len(self.memory.turns) + 1
        norm_text = self._normalize_for_match(user_text, answered_q.keywords if answered_q else None)
        red_flags = detect_answer_red_flags(
            norm_text,
            role_topic=self.memory.role_topic,
            topic=answered_q.topic if answered_q else "",
        )
        severe_flags = [desc for desc, sev in red_flags if sev]
        minor_flags = [desc for desc, sev in red_flags if not sev]

        turn_score = self.memory.score_turn_heuristic(answered_q, norm_text, severe_flags, minor_flags)
        self._last_turn_score = turn_score
        self._last_red_flag_count = len(severe_flags)

        def _record_progress() -> None:
            if answered_q is not None or severe_flags:
                self.memory.turn_scores.append(turn_score)
            if answered_q is not None:
                self.memory.record_topic_score(answered_q.topic, turn_score)
                self.memory.update_checklist(
                    answered_q.topic,
                    score=turn_score,
                    severe_count=len(severe_flags),
                    evidence=norm_text[:100],
                )
            self.memory.severe_red_flag_total += len(severe_flags)

        def _finish_interview(reply_msg: str, reason: str) -> tuple[str, float]:
            _record_progress()
            self.memory.current_question = None
            self.memory.current_followups = 0
            self.memory.ladder_depth = 0
            self.memory.phase = "completed"
            self.memory.interview_completed = True
            self.memory.completion_reason = reason
            self.memory.history.append({"role": "user", "content": user_text})
            self.memory.history.append({"role": "assistant", "content": reply_msg})
            return reply_msg, round(time.perf_counter() - t0, 2)

        def _enter_wrap_up(reason_prefix: str = "") -> tuple[str, float]:
            _record_progress()
            msg = f"{reason_prefix} {_WRAP_UP_PROMPT_REPLY}".strip()
            self.memory.current_question = None
            self.memory.current_followups = 0
            self.memory.ladder_depth = 0
            self.memory.phase = "wrap_up"
            self.memory.wrap_up_asked = True
            self.memory.history.append({"role": "user", "content": user_text})
            self.memory.history.append({"role": "assistant", "content": msg})
            return msg, round(time.perf_counter() - t0, 2)

        # Pha 4 (Wrap-up): sau khi ứng viên trả lời câu hỏi Q&A cuối cùng -> Interviewer đóng phiên
        if self.memory.phase == "wrap_up" or self.memory.wrap_up_asked:
            return _finish_interview(_CLOSING_REPLY, "interviewer_completed")

        # Xử lý câu đính chính / sửa lỗi nhận dạng giọng nói của ứng viên ("Không phải, ý của tôi là NLP...")
        if _is_correction_intent(user_text):
            corr_query = norm_text
            if re.search(r"\b(nlp|natural\s+language\s+processing)\b", corr_query, flags=re.IGNORECASE):
                corr_query = f"{corr_query} NLP LLM RAG Transformer Prompt Engineering"
            # Bỏ câu cũ bị lạc đề và chọn ngay câu mới sát chủ đề ứng viên vừa đính chính
            prev_q = self.memory.current_question
            self.memory.current_question = None
            self.memory.current_followups = 0
            self.memory.ladder_depth = 0
            redirected_q = self._select_next_question(corr_query, prefer_new_topic=True)
            if redirected_q is None and self._retriever is not None:
                cands = self._retriever.retrieve(
                    corr_query,
                    top_k=10,
                    mode="bm25",
                    allowed_topics=get_role_allowed_topics(self.memory.role_topic),
                )
                redirected_q = next((c for c in cands if c.id not in self.memory.asked_question_ids), None)
            if redirected_q is not None:
                self.memory.asked_question_ids.add(redirected_q.id)
                self.memory.current_question = redirected_q
                self.memory.phase = "deep_dive"
                reply = (
                    f"Xin lỗi bạn, hệ thống nhận dạng giọng nói vừa nghe nhầm. "
                    f"Mình ghi nhận đúng hướng bạn vừa chia sẻ và chuyển ngay sang mảng {redirected_q.topic}: {redirected_q.question}"
                )
            else:
                self.memory.current_question = prev_q
                reply = (
                    "Xin lỗi bạn, hệ thống vừa nghe nhầm. Bạn có thể chia sẻ thêm một chút về bài toán kỹ thuật chính "
                    "trong dự án bạn vừa nêu để mình đặt câu hỏi sát hơn không?"
                )
            self.memory.history.append({"role": "user", "content": user_text})
            self.memory.history.append({"role": "assistant", "content": reply})
            return reply, round(time.perf_counter() - t0, 2)

        # Ứng viên chủ động xin dừng sớm: lần 1 dưới min_turns vẫn giữ nhịp hỏi tiếp, lần 2 cho dừng ngay
        if _is_closing_intent(user_text):
            self.memory.closing_requests += 1
            if turn_idx >= self.min_turns or self.memory.closing_requests >= 2:
                return _finish_interview(_CLOSING_REPLY, "candidate_finished")
            next_q_keep = self._select_next_question(norm_text, prefer_new_topic=True)
            if next_q_keep is None:
                return _finish_interview(_CLOSING_REPLY, "candidate_finished")
            keep_reply = (
                f"Mình ghi nhận phần vừa rồi, nhưng để đánh giá đủ khách quan cần tối thiểu {self.min_turns} lượt trao đổi. "
                f"Mình chuyển sang mảng {next_q_keep.topic}: {next_q_keep.question}"
            )
            _record_progress()
            self.memory.phase = "deep_dive"
            self.memory.asked_question_ids.add(next_q_keep.id)
            self.memory.current_question = next_q_keep
            self.memory.current_followups = 0
            self.memory.ladder_depth = 0
            self.memory.history.append({"role": "user", "content": user_text})
            self.memory.history.append({"role": "assistant", "content": keep_reply})
            return keep_reply, round(time.perf_counter() - t0, 2)

        # Dự phóng điểm & lỗ hổng để kích hoạt Stopping Criteria
        projected_scores = self.memory.turn_scores + ([turn_score] if (answered_q is not None or severe_flags) else [])
        projected_avg = (sum(projected_scores) / len(projected_scores)) if projected_scores else 5.0
        projected_severe = self.memory.severe_red_flag_total + len(severe_flags)

        # Đạt trần max_turns -> đóng phiên
        if turn_idx >= self.max_turns:
            return _finish_interview(_CLOSING_REPLY, "max_turns_reached")

        # Early-Stop nhân văn cho ứng viên quá yếu sau early_stop_turns (mặc định 6 lượt)
        if turn_idx >= self.early_stop_turns and projected_avg < 4.0 and projected_severe >= 3:
            return _finish_interview(
                "Cảm ơn bạn, qua các lượt trao đổi vừa rồi mình đã có đủ cơ sở để đánh giá mức độ nắm vững kiến thức nền tảng hiện tại của bạn. "
                "Buổi phỏng vấn kết thúc tại đây, bạn hãy bấm nút Đánh giá kết thúc để xem báo cáo Rubric và lộ trình cải thiện nhé.",
                "early_stop_weak",
            )

        # Pha 1 (Warm-up & Ownership): nếu ứng viên dùng nhiều "tụi em/bên em" ở lượt đầu -> hỏi 1 lượt Ownership cá nhân
        if (
            self.memory.phase == "warmup"
            and answered_q is None
            and not self.memory.ownership_probed
            and self.min_turns >= 6
            and _uses_collective_we(user_text)
        ):
            ownership_reply = (
                "Cảm ơn bạn đã chia sẻ tổng quan dự án. "
                "Trong dự án đó, phần nào bạn trực tiếp thiết kế hoặc tự quyết định kiến trúc, và khó khăn kỹ thuật lớn nhất chính bạn đã giải quyết là gì?"
            )
            self.memory.ownership_probed = True
            self.memory.history.append({"role": "user", "content": user_text})
            self.memory.history.append({"role": "assistant", "content": ownership_reply})
            return ownership_reply, round(time.perf_counter() - t0, 2)

        # Nếu vừa xong Pha 3 (Pressure Check) hoặc sát max_turns -> chủ động chuyển sang Pha 4 (Wrap-up)
        if self.memory.phase == "pressure" or turn_idx >= self.max_turns - 1:
            return _enter_wrap_up()

        # Kiểm tra trước xem sau lượt này Checklist đã hoàn thành chưa -> đủ tín hiệu là chủ động Wrap-up ngay!
        checklist_pending_after = [
            item.topic
            for item in self.memory.checklist
            if item.status == "pending"
            and (answered_q is None or item.topic.lower() != answered_q.topic.lower())
        ]
        will_complete_checklist = bool(self.memory.checklist) and len(checklist_pending_after) == 0
        do_followup_preview = self._should_followup(user_text, turn_score=turn_score, severe_count=len(severe_flags))

        if will_complete_checklist and not do_followup_preview:
            return _enter_wrap_up(
                "Mình đã kiểm tra đầy đủ tất cả các mảng kỹ năng cốt lõi trong checklist cho vị trí này."
            )

        # Xác định chuyển sang Pha 3 (Pressure Check) hay ở Pha 2 (Deep-Dive Multi-Topic Laddering)
        projected_topics = set(self.memory.covered_topics)
        if answered_q is not None:
            projected_topics.add(answered_q.topic)

        enter_pressure = (
            not self.memory.pressure_asked
            and turn_idx >= max(4, self.min_turns - 2)
            and (len(projected_topics) >= 3 or turn_idx >= self.min_turns - 1)
        )

        if enter_pressure:
            do_followup = False
            next_phase = "pressure"
            next_q = self._select_next_question(norm_text, prefer_new_topic=False, pressure_mode=True)
        else:
            next_phase = "deep_dive"
            do_followup = self._should_followup(user_text, turn_score=turn_score, severe_count=len(severe_flags))
            next_q = None if do_followup else self._select_next_question(norm_text, prefer_new_topic=True)

        # Nếu hết câu hỏi và đã đủ min_turns -> chủ động chuyển sang Pha 4 (Wrap-up)
        if not do_followup and next_q is None and turn_idx >= self.min_turns:
            return _enter_wrap_up()

        red_flag_prefix = ""
        if severe_flags:
            red_flag_prefix = (
                f"ỨNG VIÊN ĐANG LÀM SAI NGHIÊM TRỌNG: {'; '.join(severe_flags[:2])}. "
                "TUYỆT ĐỐI KHÔNG khen và CẤM nói 'bạn đã chỉ rõ'; hãy phê bình thẳng thắn rằng cách làm này sai/nguy hiểm trong 1 câu ngắn. "
            )
        elif red_flags:
            red_flag_prefix = (
                "Ứng viên thừa nhận chưa nắm hoặc chưa triển khai phần này. "
                "KHÔNG khen; ghi nhận ngắn gọn thiếu sót trong 1 câu. "
            )

        lock_next_question = (not do_followup) and (next_q is not None) and (not self.adaptive_questioning)

        if do_followup and answered_q is not None:
            pts = "; ".join(answered_q.expected_points[:2])
            guidance = (
                f"{red_flag_prefix}"
                f"Ý đối chiếu nội bộ ({answered_q.topic} — TUYỆT ĐỐI KHÔNG đọc hay tiết lộ giải pháp này cho ứng viên): {pts}. "
                "Viết đúng 2 câu ngắn: Câu 1 nhận xét thẳng 1 điểm còn thiếu/chưa rõ; "
                "Câu 2 đặt DUY NHẤT 1 câu hỏi xoáy ngắn gọn để ứng viên tự đề xuất cách xử lý (KHÔNG giảng bài, KHÔNG nói 'Hãy tưởng tượng')."
            )
        elif next_q is not None:
            if severe_flags:
                critique_hint = red_flag_prefix
            elif answered_q is not None:
                ref_pts = "; ".join(answered_q.expected_points[:2])
                critique_hint = (
                    f"{red_flag_prefix}"
                    f"Tiêu chí đối chiếu cho câu VỪA trả lời ({answered_q.topic}): {ref_pts}. "
                    "Phản biện ngắn 1–2 câu nêu rõ 1 điểm mạnh và 1 giới hạn/rủi ro cần lưu ý trong câu trả lời vừa rồi "
                    "(KHÔNG gán ý của câu hỏi mới cho ứng viên, KHÔNG mở đầu 'Rất tốt, bạn đã đưa ra...'). "
                )
            else:
                critique_hint = (
                    f"{red_flag_prefix}"
                    "Ghi nhận ngắn gọn 1 câu về dự án hoặc hướng nghiên cứu ứng viên vừa giới thiệu "
                    "(không dùng câu mở đầu sáo rỗng 'Rất tốt, bạn đã đưa ra...'). "
                )

            if lock_next_question:
                # Khóa đồng bộ câu hỏi: LLM chỉ viết 1-2 câu nhận xét/chuyển ý, Python ghép nguyên văn next_q.question
                guidance = (
                    f"{critique_hint}"
                    f"Chỉ viết 1–2 câu nhận xét ngắn và câu dẫn chuyển sang chủ đề {next_q.topic}. "
                    "KHÔNG tự đặt câu hỏi (hệ thống sẽ tự ghép câu hỏi kỹ thuật chính xác vào cuối)."
                )
            else:
                core_kws = ", ".join(next_q.keywords[:4]) or next_q.topic
                guidance = (
                    f"{critique_hint}"
                    f"Chuyển sang mảng {next_q.topic} dựa trên ý câu hỏi: \"{next_q.question}\" (từ khóa: {core_kws}). "
                    "Viết đúng 2 câu ngắn gọn, tự nhiên: Câu 1 nhận xét nhanh ý ứng viên vừa trả lời; "
                    "Câu 2 đặt DUY NHẤT 1 câu hỏi trực diện gắn với dự án của họ (KHÔNG giảng giải, KHÔNG lộ đáp án, KHÔNG nói 'Hãy tưởng tượng')."
                )
        else:
            axis_idx = min(len(_FREEFORM_AXES) - 1, len(self.memory.turns) // 2)
            axis_name, axis_desc = _FREEFORM_AXES[axis_idx]
            if next_phase == "pressure":
                axis_name, axis_desc = _FREEFORM_AXES[-1]
                phase_hint = "Đặt DUY NHẤT 1 câu hỏi tình huống sự cố/edge case khó vừa tầm thuộc mảng "
            else:
                phase_hint = "BẮT BUỘC chuyển sang mảng mới, đặt DUY NHẤT 1 câu hỏi kỹ thuật thuộc mảng "
            guidance = (
                f"{red_flag_prefix}"
                "Phản biện ngắn gọn 1 điểm mạnh và 1 điểm cần làm rõ trong câu trả lời vừa rồi "
                "(KHÔNG mở đầu sáo rỗng 'Rất tốt, bạn đã đưa ra...', KHÔNG lặp lại cụm phiên âm lỗi của ứng viên). "
                f"Sau đó {phase_hint}'{axis_name}' ({axis_desc}) gắn với vị trí {self.memory.role_topic}. "
                "KHÔNG hỏi lại chi tiết nhỏ vừa hỏi ở lượt ngay trước và TUYỆT ĐỐI không hỏi sang mảng AI/LLM/RAG nếu không thuộc vị trí này."
            )

        req_messages = self._build_request_messages(user_text, guidance=guidance)

        try:
            resp = requests.post(
                f"{OLLAMA_BASE_URL}/api/chat",
                json={
                    "model": OLLAMA_MODEL,
                    "messages": req_messages,
                    "stream": False,
                    "options": {"temperature": 0.5, "num_ctx": 2048, "num_predict": 110 if lock_next_question else 120},
                },
                timeout=120,
            )
            resp.raise_for_status()
            raw_content = resp.json()["message"]["content"]
            if lock_next_question and next_q is not None:
                critique = _strip_questions_for_critique(raw_content)
                prefix = f"Chuyển sang mảng {next_q.topic}:" if not critique else critique
                reply = f"{prefix} {next_q.question}".strip()
            else:
                reply = _clean_reply_for_voice(raw_content)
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
        _record_progress()
        self.memory.phase = next_phase
        if next_phase == "pressure":
            self.memory.pressure_asked = True
        if do_followup:
            self.memory.current_followups += 1
            self.memory.ladder_depth += 1
        elif next_q is not None:
            self.memory.asked_question_ids.add(next_q.id)
            self.memory.current_question = next_q
            self.memory.current_followups = 0
            self.memory.ladder_depth = 0
        else:
            self.memory.current_question = None
            self.memory.phase = "completed"
            self.memory.interview_completed = True
            self.memory.completion_reason = "questions_exhausted"

        self.memory.history.append({"role": "user", "content": user_text})
        self.memory.history.append({"role": "assistant", "content": reply})

        latency = round(time.perf_counter() - t0, 2)
        return reply, latency


__all__ = ["InterviewerAgent", "InterviewMemory", "TurnRecord", "OllamaConnectionError", "detect_answer_red_flags"]
