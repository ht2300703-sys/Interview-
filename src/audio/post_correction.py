import re
import time
from dataclasses import dataclass
import requests

from src.config import OLLAMA_BASE_URL, OLLAMA_MODEL

POST_CORRECTION_SYSTEM = """Bạn là bộ sửa lỗi nhận dạng giọng nói (ASR Post-Correction) chuyên cho phỏng vấn IT tiếng Việt pha tiếng Anh (Code-Switching).
Nhiệm vụ: Sửa các từ bị nhận dạng sai do phát âm tiếng Anh bị nghe nhầm sang tiếng Việt (ví dụ: "chấp" -> "chatbot", "LRE"/"rác" -> "RAG", "đọc cơ" -> "Docker", "pai thơn" -> "Python", "ây pi ai" -> "API", "sự án" -> "dự án", "lấy tần xi" -> "latency").

Quy tắc BẮT BUỘC:
1. Chỉ sửa lỗi chính tả và lỗi nhận dạng thuật ngữ kỹ thuật dựa theo ngữ cảnh.
2. GIỮ NGUYÊN ý nghĩa, cấu trúc câu và ngôn ngữ gốc của người nói.
3. KHÔNG trả lời câu hỏi, KHÔNG giải thích, CHỈ xuất ra duy nhất câu đã sửa.
"""


@dataclass
class PostCorrectionResult:
    text: str
    latency_sec: float
    used_fallback: bool = False
    reason: str = ""


def _clean_llm_output(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", cleaned).strip()
    cleaned = re.sub(
        r"^(Bản đã sửa|Corrected|Output|Kết quả|Transcript)\s*:\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    cleaned = cleaned.strip('"').strip("'").strip()
    return cleaned


def correct_asr_text_detailed(
    raw_text: str,
    context_keywords: str = "AI Engineer, RAG, LLM, Python, FastAPI, Docker, Redis, Vector Database, Prompt Engineering, Agent, Machine Learning",
    last_question: str = "",
) -> PostCorrectionResult:
    """Sửa lỗi nhận dạng thuật ngữ IT (Code-Switching) bằng LLM local với sanity guard chống ảo giác/cắt cụt."""
    t0 = time.perf_counter()
    if not raw_text or not raw_text.strip():
        return PostCorrectionResult(text=raw_text or "", latency_sec=0.0, used_fallback=False, reason="empty_input")

    num_predict = min(512, max(256, len(raw_text.split()) * 4 + 64))
    user_prompt = (
        f"Thuật ngữ ngữ cảnh: {context_keywords}\n"
        f"Câu hỏi vừa được hỏi: {last_question or 'Giới thiệu bản thân và dự án kỹ thuật'}\n"
        f"Bản ghi âm thô (Raw ASR): {raw_text}\n"
        f"Bản đã sửa:"
    )

    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": [
                    {"role": "system", "content": POST_CORRECTION_SYSTEM},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": num_predict},
            },
            timeout=30,
        )
        resp.raise_for_status()
        raw_out = resp.json()["message"]["content"]
        corrected = _clean_llm_output(raw_out)
    except (requests.RequestException, OSError, KeyError, ValueError, TypeError):
        return PostCorrectionResult(
            text=raw_text,
            latency_sec=round(time.perf_counter() - t0, 2),
            used_fallback=True,
            reason="ollama_error",
        )

    # Sanity guards: chống output rỗng, giải thích dài dòng (hallucination) hoặc bị cắt cụt (truncation)
    if not corrected or "\n\n" in corrected or len(corrected) > max(40, int(len(raw_text) * 2.2)):
        return PostCorrectionResult(
            text=raw_text,
            latency_sec=round(time.perf_counter() - t0, 2),
            used_fallback=True,
            reason="hallucination_or_empty",
        )

    if len(raw_text) >= 40 and len(corrected) < len(raw_text) * 0.55:
        return PostCorrectionResult(
            text=raw_text,
            latency_sec=round(time.perf_counter() - t0, 2),
            used_fallback=True,
            reason="truncated",
        )

    return PostCorrectionResult(
        text=corrected,
        latency_sec=round(time.perf_counter() - t0, 2),
        used_fallback=False,
        reason="ok",
    )


def correct_asr_text(
    raw_text: str,
    context_keywords: str = "AI Engineer, RAG, LLM, Python, FastAPI, Docker, Redis, Vector Database, Prompt Engineering, Agent, Machine Learning",
    last_question: str = "",
) -> tuple[str, float]:
    """Wrapper tương thích ngược trả về (corrected_text, latency_sec)."""
    res = correct_asr_text_detailed(raw_text, context_keywords=context_keywords, last_question=last_question)
    return res.text, res.latency_sec
