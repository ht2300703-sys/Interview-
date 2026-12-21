import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field
import requests
from pydantic import BaseModel, Field

from src.config import (
    DYNAMIC_CV_QUESTION_COUNT,
    ENABLE_DYNAMIC_CV_PLANNER,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    OPENAI_PLANNER_MODEL,
    PLANNER_PROVIDER,
    TMP_AUDIO_DIR,
)
from src.rag.retriever import QuestionItem, extract_tech_keywords

ANALYZER_SYSTEM = """Bạn là CV-JD Analyzer Agent trong hệ thống phỏng vấn kỹ thuật IT.
Nhiệm vụ: Đọc CV ứng viên và JD (Job Description), sau đó trả về DUY NHẤT một đối tượng JSON hợp lệ theo đúng cấu trúc sau:
{
  "candidate_summary": "Tóm tắt ngắn gọn 1-2 câu về ứng viên",
  "projects": ["Tên dự án thực tế hoặc đồ án nổi bật trong CV (để rỗng [] nếu CV không có dự án)"],
  "skills_matched": ["kỹ năng 1", "kỹ năng 2"],
  "skill_gaps": ["lỗ hổng cần hỏi sâu 1", "lỗ hổng 2"],
  "tech_keywords": ["RAG", "LLM", "Python", "Docker"],
  "search_query": "Chuỗi từ khóa tiếng Việt và tiếng Anh để truy xuất câu hỏi phỏng vấn phù hợp nhất"
}
KHÔNG giải thích thêm ngoài JSON."""


class _CVJDAnalysisSchema(BaseModel):
    candidate_summary: str = ""
    projects: list[str] = Field(default_factory=list)
    skills_matched: list[str] = Field(default_factory=list)
    skill_gaps: list[str] = Field(default_factory=list)
    tech_keywords: list[str] = Field(default_factory=list)
    search_query: str = ""


@dataclass
class CVJDAnalysis:
    candidate_summary: str = ""
    projects: list[str] = field(default_factory=list)
    skills_matched: list[str] = field(default_factory=list)
    skill_gaps: list[str] = field(default_factory=list)
    tech_keywords: list[str] = field(default_factory=list)
    search_query: str = ""
    used_fallback: bool = False
    error_detail: str = ""


def _extract_cv_projects_fallback(cv_text: str) -> list[str]:
    """Trích nhanh dòng tiêu đề dự án trong CV khi LLM không chạy hoặc bỏ sót."""
    if not (cv_text or "").strip():
        return []
    found: list[str] = []
    for line in cv_text.splitlines():
        clean = line.strip(" -•*\t")
        if 8 <= len(clean) <= 120 and re.search(r"\b(project|dự án|đồ án|hệ thống|ứng dụng|chatbot|platform|pipeline)\b", clean, flags=re.IGNORECASE):
            if clean not in found:
                found.append(clean)
        if len(found) >= 3:
            break
    return found


def _ensure_str_list(val) -> list[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if isinstance(val, str) and val.strip():
        return [part.strip() for part in val.split(",") if part.strip()]
    return []


def _parse_json_object(raw: str) -> dict:
    raw = (raw or "").strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    start = raw.find("{")
    if start == -1:
        raise ValueError("Không tìm thấy khối JSON trong phản hồi LLM.")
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
    raise ValueError("JSON trong phản hồi LLM không hợp lệ.")


def analyze_cv_jd(
    cv_text: str,
    jd_text: str,
    fallback_role: str = "AI Engineer (RAG, LLM, Python)",
) -> CVJDAnalysis:
    """Phân tích CV và JD bằng Ollama local để tìm skill gaps và trích thuật ngữ IT cho ASR + RAG."""
    base_keywords = extract_tech_keywords(f"{cv_text}\n{jd_text}\n{fallback_role}")
    if not (cv_text or "").strip() and not (jd_text or "").strip():
        return CVJDAnalysis(
            candidate_summary=f"Phỏng vấn theo vị trí mặc định: {fallback_role}",
            skills_matched=[],
            skill_gaps=[fallback_role],
            tech_keywords=base_keywords or ["AI Engineer", "RAG", "LLM", "Python", "Docker", "Redis", "API"],
            search_query=fallback_role,
            used_fallback=False,
        )

    prompt = (
        f"=== JD (Vị trí: {fallback_role}) ===\n{(jd_text or '')[:2000] or fallback_role}\n\n"
        f"=== CV ỨNG VIÊN ===\n{(cv_text or '')[:2000] or 'Chưa cung cấp CV'}\n\n"
        "Hãy phân tích và trả về JSON:"
    )

    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "format": "json",
                "messages": [
                    {"role": "system", "content": ANALYZER_SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                "stream": False,
                "options": {"temperature": 0.1, "num_predict": 350},
            },
            timeout=60,
        )
        resp.raise_for_status()
        raw = resp.json()["message"]["content"].strip()
        data = _parse_json_object(raw)
        schema = _CVJDAnalysisSchema(
            candidate_summary=str(data.get("candidate_summary", "")).strip(),
            projects=_ensure_str_list(data.get("projects"))[:4],
            skills_matched=_ensure_str_list(data.get("skills_matched")),
            skill_gaps=_ensure_str_list(data.get("skill_gaps")),
            tech_keywords=_ensure_str_list(data.get("tech_keywords")),
            search_query=str(data.get("search_query", "")).strip() or fallback_role,
        )
        merged_keywords = extract_tech_keywords(
            f"{cv_text}\n{jd_text}\n{fallback_role}",
            extra_keywords=schema.tech_keywords,
        )
        projects = schema.projects or _extract_cv_projects_fallback(cv_text)
        return CVJDAnalysis(
            candidate_summary=schema.candidate_summary or f"Phỏng vấn vị trí {fallback_role}",
            projects=projects,
            skills_matched=schema.skills_matched,
            skill_gaps=schema.skill_gaps,
            tech_keywords=merged_keywords or ["AI Engineer", "RAG", "LLM", "Python"],
            search_query=schema.search_query,
            used_fallback=False,
        )
    except Exception as exc:
        return CVJDAnalysis(
            candidate_summary=f"Phỏng vấn vị trí {fallback_role}",
            projects=_extract_cv_projects_fallback(cv_text),
            skills_matched=[],
            skill_gaps=[fallback_role],
            tech_keywords=base_keywords or ["AI Engineer", "RAG", "LLM", "Python", "Docker", "Redis"],
            search_query=f"{fallback_role} {(jd_text or '')[:200]}".strip(),
            used_fallback=True,
            error_detail=f"{type(exc).__name__}: {exc}",
        )


DYNAMIC_PLANNER_SYSTEM = """Bạn là Technical Interview Planner.
Nhiệm vụ: Sinh các câu hỏi phỏng vấn kỹ thuật chuyên sâu bám sát dự án trong CV và skill gaps của ứng viên.
Trả về DUY NHẤT một đối tượng JSON hợp lệ theo cấu trúc:
{
  "questions": [
    {
      "topic": "Tên chủ đề ngắn gọn",
      "difficulty": "Middle",
      "question": "1 câu hỏi tình huống/kiến trúc bằng tiếng Việt gắn trực tiếp với dự án/kỹ năng trong CV",
      "expected_points": ["Ý chuẩn kỹ thuật 1", "Ý chuẩn kỹ thuật 2", "Ý chuẩn kỹ thuật 3"],
      "keywords": ["Keyword1", "Keyword2", "Keyword3"]
    }
  ]
}
KHÔNG giải thích ngoài JSON."""


class _DynamicQuestionItemSchema(BaseModel):
    topic: str = "CV Project"
    difficulty: str = "Middle"
    question: str
    expected_points: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)


_PII_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PII_PHONE_RE = re.compile(r"(?:\+84|0)(?:[\s.\-]?\d){8,10}\b")
_PII_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)


def redact_pii_for_external_api(text: str) -> str:
    """Ẩn danh email, số điện thoại và link cá nhân trước khi gửi trích đoạn CV ra API ngoài."""
    cleaned = _PII_EMAIL_RE.sub("[EMAIL]", text or "")
    cleaned = _PII_PHONE_RE.sub("[PHONE]", cleaned)
    cleaned = _PII_URL_RE.sub("[LINK]", cleaned)
    return cleaned


def _planner_cache_path(cache_key: str) -> str:
    cache_dir = os.path.join(TMP_AUDIO_DIR, "planner_cache")
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, f"{cache_key}.json")


def _load_planner_cache(cache_key: str) -> list[QuestionItem] | None:
    path = _planner_cache_path(cache_key)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, list) or not raw:
            return None
        return [QuestionItem(**item) for item in raw]
    except Exception:
        return None


def _save_planner_cache(cache_key: str, items: list[QuestionItem]) -> None:
    if not items:
        return
    path = _planner_cache_path(cache_key)
    try:
        payload = [
            {
                "id": q.id,
                "topic": q.topic,
                "difficulty": q.difficulty,
                "question": q.question,
                "expected_points": list(q.expected_points),
                "keywords": list(q.keywords),
                "score": q.score,
            }
            for q in items
        ]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


_GEMINI_RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "questions": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "topic": {"type": "STRING"},
                    "difficulty": {"type": "STRING", "enum": ["Junior", "Middle", "Senior"]},
                    "question": {"type": "STRING"},
                    "expected_points": {"type": "ARRAY", "items": {"type": "STRING"}},
                    "keywords": {"type": "ARRAY", "items": {"type": "STRING"}},
                },
                "required": ["topic", "difficulty", "question", "expected_points", "keywords"],
            },
        }
    },
    "required": ["questions"],
}


def _call_gemini_planner(system_prompt: str, user_prompt: str) -> dict:
    if not GEMINI_API_KEY:
        raise RuntimeError("Thiếu GEMINI_API_KEY trong .env.")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    resp = requests.post(
        url,
        params={"key": GEMINI_API_KEY},
        json={
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json",
                "responseSchema": _GEMINI_RESPONSE_SCHEMA,
            },
        },
        timeout=25,
    )
    resp.raise_for_status()
    body = resp.json()
    text = body["candidates"][0]["content"]["parts"][0]["text"]
    return _parse_json_object(text)


def _call_openai_compat_planner(system_prompt: str, user_prompt: str) -> dict:
    if not OPENAI_API_KEY:
        raise RuntimeError("Thiếu OPENAI_API_KEY trong .env.")
    url = f"{OPENAI_BASE_URL}/chat/completions"
    resp = requests.post(
        url,
        headers={
            "Authorization": f"Bearer {OPENAI_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": OPENAI_PLANNER_MODEL,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        },
        timeout=25,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    return _parse_json_object(content)


def _call_ollama_planner(system_prompt: str, user_prompt: str) -> dict:
    resp = requests.post(
        f"{OLLAMA_BASE_URL}/api/chat",
        json={
            "model": OLLAMA_MODEL,
            "format": "json",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {"temperature": 0.2, "num_predict": 800},
        },
        timeout=90,
    )
    resp.raise_for_status()
    return _parse_json_object(resp.json()["message"]["content"])


def _build_question_blueprint(
    analysis: CVJDAnalysis,
    candidate_level: str,
    target_n: int,
    in_bank: bool,
) -> str:
    has_projects = bool(analysis.projects)
    if candidate_level == "intern_fresher" and not has_projects:
        return (
            f"Ứng viên Intern/Fresher chưa có dự án thực tế: sinh {target_n} câu tập trung kiểm tra kiến thức nền tảng cốt lõi "
            "(phần lớn mức Junior, 1 câu tình huống cơ bản mức Middle) theo tech stack trong JD, chia đều tối thiểu 3 chủ đề con."
        )
    if has_projects:
        return (
            f"Ứng viên có dự án thực tế ({', '.join(analysis.projects[:3])}): sinh {target_n} câu chia làm 3 nhóm: "
            "(1) 2–3 câu Project Deep-Dive xoáy thẳng vào kiến trúc, trade-off và sự cố của dự án trong CV; "
            "(2) 2–3 câu JD Skill Gaps nhắm vào kỹ năng JD yêu cầu nhưng CV còn mờ; "
            f"(3) 1 câu Pressure/Edge-Case phù hợp cấp độ {candidate_level}. Chia tối thiểu 3 chủ đề con khác nhau."
        )
    scope_note = (
        "Vị trí nằm ngoài kho câu hỏi có sẵn nên cần phủ đều 3–4 chủ đề con trọng tâm của vị trí này."
        if not in_bank
        else "Chia đều thành 3–4 chủ đề con khác nhau để tránh trùng lặp."
    )
    return f"Sinh {target_n} câu hỏi kỹ thuật sát JD và kỹ năng ứng viên ở cấp độ {candidate_level}. {scope_note}"


def generate_dynamic_questions(
    analysis: CVJDAnalysis,
    cv_text: str = "",
    jd_text: str = "",
    count: int | None = None,
    enabled: bool | None = None,
    provider: str | None = None,
    role_topic: str = "",
    candidate_level: str = "auto",
    in_bank: bool = True,
) -> list[QuestionItem]:
    """Sinh bộ câu hỏi động từ CV/JD qua Gemini, OpenAI-compatible (Groq/OpenRouter) hoặc Ollama; tự fallback [] khi lỗi."""
    resolved_provider = (provider or PLANNER_PROVIDER or "bank").strip().lower()
    if resolved_provider == "bank":
        # Tương thích ngược với cờ ENABLE_DYNAMIC_CV_PLANNER=true (dùng Ollama)
        is_enabled = ENABLE_DYNAMIC_CV_PLANNER if enabled is None else bool(enabled)
        if not is_enabled:
            return []
        resolved_provider = "ollama"
    elif enabled is False:
        return []

    has_input = bool((cv_text or "").strip() or (jd_text or "").strip() or analysis.projects or (role_topic or "").strip())
    if not has_input:
        return []
    # Với Ollama cục bộ vẫn yêu cầu có CV hoặc JD để tránh gọi thừa trên CPU
    if resolved_provider == "ollama" and not (cv_text or "").strip() and not (jd_text or "").strip():
        return []

    default_n = DYNAMIC_CV_QUESTION_COUNT if resolved_provider in ("gemini", "openai_compat") else min(3, DYNAMIC_CV_QUESTION_COUNT)
    target_n = max(1, min(8, default_n if count is None else int(count)))

    safe_cv = redact_pii_for_external_api((cv_text or "")[:1800]) if resolved_provider != "ollama" else (cv_text or "")[:1200]
    safe_jd = (jd_text or "")[:1200]
    cache_payload = json.dumps(
        {
            "p": resolved_provider,
            "r": role_topic,
            "l": candidate_level,
            "n": target_n,
            "cv": safe_cv,
            "jd": safe_jd,
            "proj": analysis.projects,
            "gaps": analysis.skill_gaps,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    cache_key = hashlib.sha256(cache_payload.encode("utf-8")).hexdigest()[:16]
    cached = _load_planner_cache(cache_key)
    if cached is not None:
        return cached

    blueprint = _build_question_blueprint(analysis, candidate_level, target_n, in_bank)
    prompt = (
        f"Vị trí ứng tuyển: {role_topic or analysis.search_query}\n"
        f"Cấp độ ứng viên: {candidate_level}\n"
        f"Yêu cầu phân bổ: {blueprint}\n"
        f"Tóm tắt ứng viên: {analysis.candidate_summary}\n"
        f"Dự án trong CV: {', '.join(analysis.projects) or 'Chưa nêu rõ'}\n"
        f"Kỹ năng khớp: {', '.join(analysis.skills_matched) or 'Không rõ'}\n"
        f"Skill gaps cần khai thác: {', '.join(analysis.skill_gaps) or 'Không rõ'}\n"
        f"Từ khóa công nghệ: {', '.join(analysis.tech_keywords)}\n"
        f"Trích đoạn CV (đã ẩn danh PII): {safe_cv or 'Chưa cung cấp'}\n"
        f"Trích đoạn JD: {safe_jd or 'Chưa cung cấp'}\n"
        "Trả về JSON danh sách câu hỏi kỹ thuật tiếng Việt (giữ nguyên thuật ngữ IT tiếng Anh):"
    )

    try:
        if resolved_provider == "gemini":
            data = _call_gemini_planner(DYNAMIC_PLANNER_SYSTEM, prompt)
            id_prefix = "api"
        elif resolved_provider == "openai_compat":
            data = _call_openai_compat_planner(DYNAMIC_PLANNER_SYSTEM, prompt)
            id_prefix = "api"
        else:
            data = _call_ollama_planner(DYNAMIC_PLANNER_SYSTEM, prompt)
            id_prefix = "dyn"

        raw_qs = data.get("questions", [])
        if not isinstance(raw_qs, list):
            return []

        items: list[QuestionItem] = []
        seen_q: set[str] = set()
        for raw_item in raw_qs:
            if len(items) >= target_n or not isinstance(raw_item, dict):
                continue
            q_text = str(raw_item.get("question", "")).strip()
            q_key = q_text.lower()
            if not q_text or q_key in seen_q:
                continue
            seen_q.add(q_key)
            topic = str(raw_item.get("topic", "CV Project")).strip() or "CV Project"
            diff = str(raw_item.get("difficulty", "Middle")).strip()
            if diff not in ("Junior", "Middle", "Senior"):
                diff = "Middle"
            exp_pts = _ensure_str_list(raw_item.get("expected_points"))[:4]
            kws = _ensure_str_list(raw_item.get("keywords"))[:5] or extract_tech_keywords(q_text)[:4]
            validated = _DynamicQuestionItemSchema(
                topic=topic,
                difficulty=diff,
                question=q_text,
                expected_points=exp_pts or ["Phân tích kiến trúc, trade-off và rủi ro triển khai thực tế"],
                keywords=kws or [topic],
            )
            items.append(
                QuestionItem(
                    id=f"{id_prefix}_{len(items) + 1:02d}",
                    topic=validated.topic,
                    difficulty=validated.difficulty,
                    question=validated.question,
                    expected_points=validated.expected_points,
                    keywords=validated.keywords,
                    score=1.0,
                )
            )
        if items:
            _save_planner_cache(cache_key, items)
        return items
    except Exception as exc:
        print(f"[Planner] Provider '{resolved_provider}' lỗi, fallback về RAG bank: {exc}", file=sys.stderr)
        return []
