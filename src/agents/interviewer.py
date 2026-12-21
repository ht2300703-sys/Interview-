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

SYSTEM_PROMPT = """Bạn là một Senior Technical Interviewer sắc sảo, phỏng vấn chuyên sâu bằng tiếng Việt (giữ nguyên thuật ngữ IT tiếng Anh).

Nguyên tắc phản hồi (câu trả lời sẽ được đọc qua TTS):
1. Viết 3–5 câu ngắn gọn, tự nhiên như nói chuyện; KHÔNG dùng markdown, dấu sao hay gạch đầu dòng.
2. PHẢN BIỆN KỸ THUẬT thay vì chỉ tóm tắt: chỉ ra cụ thể 1 điểm ứng viên nêu đúng và 1 lỗ hổng, rủi ro hoặc trade-off thực tế (độ trễ, mở rộng, lỗi hệ thống, bảo mật). KHÔNG mở đầu lặp kiểu "Rất tốt, bạn đã đưa ra..." hay "Bạn đã đưa ra...".
3. Chỉ đặt DUY NHẤT 1 câu hỏi mỗi lượt (tối đa 1 dấu "?"), ưu tiên câu hỏi tình huống/edge case/trade-off. KHÔNG dùng mẫu câu lựa chọn "Hay bạn muốn...".
4. Khi chỉ dẫn hệ thống yêu cầu chuyển sang câu hỏi mới, BẮT BUỘC đặt đúng câu hỏi mới đó; KHÔNG tự bịa thuật ngữ ngoài câu hỏi và lời ứng viên.
5. Nếu lời ứng viên có cụm phiên âm tiếng Việt bị nghe nhầm (vd: "két nét guốc", "ét qui eo lai", "uốc ma nê gơ"), hãy tự chuyển sang thuật ngữ tiếng Anh chuẩn hoặc diễn đạt bằng tiếng Việt, TUYỆT ĐỐI không lặp lại cụm phiên âm lỗi.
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

_CLOSING_REPLY = (
    "Cảm ơn bạn đã tham gia buổi phỏng vấn hôm nay. "
    "Bộ phận tuyển dụng sẽ tổng hợp đánh giá và phản hồi kết quả cho bạn trong vòng 3 đến 5 ngày làm việc. "
    "Bạn có thể bấm nút Đánh giá kết thúc để xem báo cáo Rubric chi tiết nhé."
)
_WRAP_UP_PROMPT_REPLY = (
    "Mình đã nắm khá rõ về nền tảng chuyên môn, cách làm việc và định hướng của bạn. "
    "Trước khi kết thúc, bạn có câu hỏi nào dành cho mình về vị trí, sản phẩm hoặc quy trình làm việc của team không?"
)

_BEHAVIORAL_QUESTIONS: dict[str, str] = {
    "intern_fresher": (
        "Chuyển sang phần kỹ năng làm việc nhóm: hãy kể về một lần trong đồ án hoặc cuộc thi nhóm xảy ra bất đồng ý kiến "
        "hoặc trễ tiến độ, chính bạn đã xử lý tình huống đó thế nào và kết quả ra sao?"
    ),
    "default": (
        "Chuyển sang phần tình huống thực tế: hãy kể về một lần bạn gặp bất đồng kỹ thuật với đồng đội hoặc đối mặt với deadline gấp/sự cố sản phẩm, "
        "cụ thể bạn đã hành động thế nào và kết quả đạt được ra sao?"
    ),
}

_MOTIVATION_QUESTION = (
    "Chuyển sang phần trao đổi về mức độ phù hợp: điều gì khiến bạn quan tâm tới vị trí này, "
    "định hướng 1 đến 2 năm tới của bạn là gì, và thời gian bạn có thể bắt đầu công việc cũng như hình thức làm việc mong muốn ra sao?"
)

_STAR_ACTION_RE = re.compile(
    r"\b(?:em\s+(?:đã|trực\s+tiếp|chủ\s+động|đề\s+xuất|ngồi\s+lại|chia\s+lại|viết|sửa|trao\s+đổi|thống\s+nhất)|"
    r"tôi\s+(?:đã|trực\s+tiếp|chủ\s+động|đề\s+xuất|sửa|trao\s+đổi))\b",
    flags=re.IGNORECASE,
)
_STAR_RESULT_RE = re.compile(
    r"\b(?:kết\s+quả|cuối\s+cùng|nhờ\s+vậy|sau\s+đó|kịp\s+deadline|đúng\s+hạn|giảm\s+được|tăng\s+lên|rút\s+ra|bài\s+học|thành\s+công)\b",
    flags=re.IGNORECASE,
)
_NO_QUESTION_RE = re.compile(
    r"\b(?:không\s+có\s+câu\s+hỏi|hết\s+rồi|không\s+còn\s+gì|dạ\s+không\b|em\s+không\s+hỏi)\b",
    flags=re.IGNORECASE,
)


def _check_star_sufficiency(text: str) -> tuple[bool, list[str]]:
    """Kiểm tra nhanh câu trả lời hành vi đã đủ Action & Result theo mô hình STAR chưa."""
    src = (text or "").strip()
    missing: list[str] = []
    if not _STAR_ACTION_RE.search(src):
        missing.append("hành động cụ thể của chính bạn (Action)")
    if not _STAR_RESULT_RE.search(src):
        missing.append("kết quả thực tế hoặc bài học rút ra (Result)")
    sufficient = (len(missing) == 0) and (len(src.split()) >= 25)
    return sufficient, missing


def _has_real_project_signal(analysis: CVJDAnalysis | None, user_text: str = "") -> bool:
    if analysis and getattr(analysis, "projects", None):
        return True
    low = (user_text or "").lower()
    return bool(
        re.search(
            r"\b(?:dự\s*án|đồ\s*án|project|hệ\s*thống|ứng\s*dụng|chatbot|microservice|deploy|production|web\s+bán\s+hàng)\b",
            low,
        )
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
            projects = ", ".join(getattr(self.memory.analysis, "projects", []) or [])
            proj_line = (
                f"\nDự án thực tế trong CV cần xác thực: {projects}. Ưu tiên hỏi xoáy vào kiến trúc, vai trò cá nhân và sự cố trong các dự án này."
                if projects
                else "\nCV chưa nêu rõ dự án thực tế: nếu ứng viên còn mới, ưu tiên kiểm tra kiến thức nền tảng cốt lõi."
            )
            extra += f"\nTóm tắt ứng viên: {self.memory.analysis.candidate_summary}{proj_line}\nSkill gaps cần khai thác: {gaps}"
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
        """Quyết định Laddering: đào sâu tối đa 2 nấc (Cơ chế -> Failure/Scale), chuyển chủ đề khi Bottoming Out hoặc Diminishing Returns."""
        if self.memory.current_question is None:
            return False
        depth = self.memory.ladder_depth
        # Chạm trần 2 nấc follow-up (tổng 3 lượt trên 1 chủ đề) -> bắt buộc đổi mảng năng lực
        if depth >= 2:
            return False
        # Bottoming Out: đã hỏi xoáy 1 lần mà vẫn dính lỗi nghiêm trọng hoặc điểm yếu -> dừng mảng này nhân văn
        if depth >= 1 and (severe_count > 0 or turn_score < 4.5):
            return False
        # Diminishing Returns: đã hỏi xoáy 1 lần và đạt điểm xuất sắc -> đủ tín hiệu dương, chuyển mảng mới
        if depth >= 1 and turn_score >= 8.5:
            return False

        words = user_text.split()
        # Ứng viên tiềm năng (trả lời sâu >= 40 từ, điểm >= 8.0, không lỗi nghiêm trọng) -> leo tiếp nấc thang độ khó
        if severe_count == 0 and turn_score >= 8.0 and len(words) >= 40:
            return True
        if depth >= 1:
            return False
        if len(words) < 25:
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

        # Pha 5 (Giải đáp & Kết thúc): nếu ứng viên đặt câu hỏi ngược -> LLM trả lời thật + hẹn kết quả
        if self.memory.phase == "wrap_up" or self.memory.wrap_up_asked:
            has_candidate_q = bool(user_text.strip()) and not _NO_QUESTION_RE.search(user_text) and (
                "?" in user_text or len(user_text.split()) >= 5
            )
            if has_candidate_q:
                self.memory.candidate_asked_question = True
                qa_guidance = (
                    "Ứng viên vừa đặt câu hỏi ngược ở cuối buổi phỏng vấn. "
                    "Hãy giải đáp ngắn gọn, thực tế và lịch sự (2–3 câu) với vai trò đại diện team kỹ thuật/tuyển dụng, "
                    "sau đó thông báo HR sẽ phản hồi kết quả trong 3–5 ngày làm việc và mời ứng viên bấm nút Đánh giá kết thúc. "
                    "TUYỆT ĐỐI KHÔNG đặt thêm câu hỏi mới."
                )
                try:
                    resp = requests.post(
                        f"{OLLAMA_BASE_URL}/api/chat",
                        json={
                            "model": OLLAMA_MODEL,
                            "messages": self._build_request_messages(user_text, guidance=qa_guidance),
                            "stream": False,
                            "options": {"temperature": 0.5, "num_predict": 200},
                        },
                        timeout=120,
                    )
                    resp.raise_for_status()
                    qa_reply = _clean_reply_for_voice(resp.json()["message"]["content"])
                    if qa_reply:
                        return _finish_interview(qa_reply, "interviewer_completed")
                except Exception:
                    pass
            return _finish_interview(_CLOSING_REPLY, "interviewer_completed")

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

        # Pha 1 -> 2 (Xác thực nền tảng): nếu có dự án thực tế & nói nhiều "tụi em" -> hỏi Ownership;
        # nếu ứng viên Intern/Fresher chưa có dự án thực tế -> bỏ qua Ownership để tập trung sấy kiến thức nền
        has_project = _has_real_project_signal(self.memory.analysis, user_text)
        if (
            self.memory.phase == "warmup"
            and answered_q is None
            and not self.memory.ownership_probed
            and self.min_turns >= 6
            and has_project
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

        # Pha 4 (Động lực & Mức độ khớp) vừa xong -> chuyển sang Pha 5 (Giải đáp & Kết thúc)
        if self.memory.phase == "motivation":
            self.memory.motivation_done = True
            return _enter_wrap_up("Cảm ơn bạn đã chia sẻ rõ về định hướng và kỳ vọng công việc.")

        # Pha 3 (Behavioral / STAR): kiểm tra độ đủ thông tin (Phase Sufficiency Gate)
        if self.memory.phase == "behavioral":
            self.memory.behavioral_turns += 1
            star_ok, missing_star = _check_star_sufficiency(user_text)
            # Đủ STAR hoặc đã hỏi 2 lượt -> ngắt pha Behavioral, chuyển ngay sang Pha 4 (Động lực & Mức độ khớp)
            if star_ok or self.memory.behavioral_turns >= 2 or turn_idx >= self.max_turns - 2:
                self.memory.behavioral_done = True
                self.memory.phase = "motivation"
                self.memory.current_question = None
                self.memory.current_followups = 0
                self.memory.ladder_depth = 0
                mot_reply = f"Cảm ơn chia sẻ của bạn. {_MOTIVATION_QUESTION}"
                self.memory.history.append({"role": "user", "content": user_text})
                self.memory.history.append({"role": "assistant", "content": mot_reply})
                return mot_reply, round(time.perf_counter() - t0, 2)
            # Thiếu Action hoặc Result -> đào sâu đúng 1 lượt theo STAR
            miss_txt = " và ".join(missing_star)
            star_probe = (
                f"Mình hiểu bối cảnh bạn vừa nêu, nhưng bạn có thể nói rõ hơn về {miss_txt} trong tình huống đó được không?"
            )
            self.memory.history.append({"role": "user", "content": user_text})
            self.memory.history.append({"role": "assistant", "content": star_probe})
            return star_probe, round(time.perf_counter() - t0, 2)

        # Đủ tín hiệu chuyên môn (Pha 2) hoặc vừa xong Pressure Check -> chuyển sang Pha 3 (Behavioral STAR) nếu chưa hỏi
        projected_topics = set(self.memory.covered_topics)
        if answered_q is not None:
            projected_topics.add(answered_q.topic)

        tech_sufficient = (
            self.memory.phase == "pressure"
            or (turn_idx >= max(3, self.min_turns - 2) and (len(projected_topics) >= 2 or turn_idx >= self.min_turns - 1))
        )
        if not self.memory.behavioral_done and tech_sufficient and turn_idx < self.max_turns - 1:
            _record_progress()
            self.memory.phase = "behavioral"
            self.memory.current_question = None
            self.memory.current_followups = 0
            self.memory.ladder_depth = 0
            beh_q = _BEHAVIORAL_QUESTIONS.get(self.memory.candidate_level, _BEHAVIORAL_QUESTIONS["default"])
            self.memory.history.append({"role": "user", "content": user_text})
            self.memory.history.append({"role": "assistant", "content": beh_q})
            return beh_q, round(time.perf_counter() - t0, 2)

        # Nếu đã xong các pha hoặc sát max_turns -> chuyển sang Pha 5 (Wrap-up)
        if self.memory.phase == "pressure" or turn_idx >= self.max_turns - 1:
            return _enter_wrap_up()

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
            pts = "; ".join(answered_q.expected_points[:3])
            if self.memory.ladder_depth == 0:
                ladder_hint = "Nấc 1 (Cơ chế & Trade-off): hỏi sâu hơn vào cơ chế bên dưới hoặc sự đánh đổi kỹ thuật."
            else:
                ladder_hint = "Nấc 2 (Failure Mode & Scale 10x): đặt tình huống sự cố production, quá tải hoặc dữ liệu nhiễu."
            probe_mode = (
                f"Ứng viên trả lời tốt — {ladder_hint} Đặt DUY NHẤT 1 câu hỏi nâng độ khó."
                if (len(severe_flags) == 0 and turn_score >= 8.0)
                else f"Nêu thẳng 1 điểm còn thiếu hoặc rủi ro (KHÔNG mở đầu 'Rất tốt, bạn đã đưa ra...'). {ladder_hint} Đặt DUY NHẤT 1 câu hỏi."
            )
            guidance = (
                f"{red_flag_prefix}"
                f"Tiêu chí đối chiếu cho câu ứng viên VỪA trả lời ({answered_q.topic}): {pts}. "
                f"{probe_mode}"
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
                    f"Sau đó dựa trên khung câu hỏi ({next_q.topic}/{next_q.difficulty}): \"{next_q.question}\" "
                    f"(từ khóa cốt lõi cần giữ: {core_kws}), hãy viết lại thành DUY NHẤT 1 câu hỏi tình huống "
                    "gắn trực tiếp với dự án ứng viên vừa chia sẻ."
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
                    "options": {"temperature": 0.6, "num_predict": 160 if lock_next_question else 240},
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
