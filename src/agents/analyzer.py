import json
from dataclasses import dataclass, field
import requests
from pydantic import BaseModel, Field

from src.config import OLLAMA_BASE_URL, OLLAMA_MODEL
from src.rag.retriever import extract_tech_keywords

ANALYZER_SYSTEM = """Bạn là CV-JD Analyzer Agent trong hệ thống phỏng vấn kỹ thuật IT.
Nhiệm vụ: Đọc CV ứng viên và JD (Job Description), sau đó trả về DUY NHẤT một đối tượng JSON hợp lệ theo đúng cấu trúc sau:
{
  "candidate_summary": "Tóm tắt ngắn gọn 1-2 câu về ứng viên",
  "skills_matched": ["kỹ năng 1", "kỹ năng 2"],
  "skill_gaps": ["lỗ hổng cần hỏi sâu 1", "lỗ hổng 2"],
  "tech_keywords": ["RAG", "LLM", "Python", "Docker"],
  "search_query": "Chuỗi từ khóa tiếng Việt và tiếng Anh để truy xuất câu hỏi phỏng vấn phù hợp nhất"
}
KHÔNG giải thích thêm ngoài JSON."""


class _CVJDAnalysisSchema(BaseModel):
    candidate_summary: str = ""
    skills_matched: list[str] = Field(default_factory=list)
    skill_gaps: list[str] = Field(default_factory=list)
    tech_keywords: list[str] = Field(default_factory=list)
    search_query: str = ""


@dataclass
class CVJDAnalysis:
    candidate_summary: str = ""
    skills_matched: list[str] = field(default_factory=list)
    skill_gaps: list[str] = field(default_factory=list)
    tech_keywords: list[str] = field(default_factory=list)
    search_query: str = ""
    used_fallback: bool = False
    error_detail: str = ""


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
            skills_matched=_ensure_str_list(data.get("skills_matched")),
            skill_gaps=_ensure_str_list(data.get("skill_gaps")),
            tech_keywords=_ensure_str_list(data.get("tech_keywords")),
            search_query=str(data.get("search_query", "")).strip() or fallback_role,
        )
        merged_keywords = extract_tech_keywords(
            f"{cv_text}\n{jd_text}\n{fallback_role}",
            extra_keywords=schema.tech_keywords,
        )
        return CVJDAnalysis(
            candidate_summary=schema.candidate_summary or f"Phỏng vấn vị trí {fallback_role}",
            skills_matched=schema.skills_matched,
            skill_gaps=schema.skill_gaps,
            tech_keywords=merged_keywords or ["AI Engineer", "RAG", "LLM", "Python"],
            search_query=schema.search_query,
            used_fallback=False,
        )
    except Exception as exc:
        return CVJDAnalysis(
            candidate_summary=f"Phỏng vấn vị trí {fallback_role}",
            skills_matched=[],
            skill_gaps=[fallback_role],
            tech_keywords=base_keywords or ["AI Engineer", "RAG", "LLM", "Python", "Docker", "Redis"],
            search_query=f"{fallback_role} {(jd_text or '')[:200]}".strip(),
            used_fallback=True,
            error_detail=f"{type(exc).__name__}: {exc}",
        )
