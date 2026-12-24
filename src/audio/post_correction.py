import re
import time
from dataclasses import dataclass
import requests

from src.config import OLLAMA_BASE_URL, OLLAMA_MODEL

POST_CORRECTION_SYSTEM = """Bạn là bộ sửa lỗi chính tả thuật ngữ IT cho bản ghi âm tiếng Việt pha tiếng Anh (Code-Switching).

Quy tắc BẮT BUỘC:
1. CHỈ sửa các thuật ngữ IT/tiếng Anh bị nghe nhầm (ví dụ: "rắc" -> "RAG", "Titan"/"pai thơn" -> "Python", "két" -> "cache", "ATI" -> "API", "TUV RAM" -> "GPU VRAM", "logo" -> "local").
2. TUYỆT ĐỐI GIỮ NGUYÊN toàn bộ đại từ và từ tiếng Việt thường: KHÔNG đổi "em" thành "tôi", KHÔNG đổi "dùng" thành "sử dụng", KHÔNG thêm lời mở đầu hay giải thích.
3. Nếu câu không có lỗi thuật ngữ IT, giữ NGUYÊN VĂN câu gốc.

Ví dụ:
Input: Em dùng rắc kết hợp BM25 để giảm hallucination cho LLM.
Output: Em dùng RAG kết hợp BM25 để giảm hallucination cho LLM.

Input: Trong AI Agent, em dùng Episodic Memory để ghi nhớ lịch sử phỏng vấn.
Output: Trong AI Agent, em dùng Episodic Memory để ghi nhớ lịch sử phỏng vấn.

Input: Hệ thống dùng FastAPI với Titan và đọc cơ để chạy backend.
Output: Hệ thống dùng FastAPI với Python và Docker để chạy backend.
"""

# (regex_pattern, replacement, required_context_term_or_None)
# Các từ ngắn dễ trùng tiếng Việt thường chỉ thay khi thuật ngữ đích xuất hiện trong context_keywords
_PHONETIC_IT_RULES: list[tuple[str, str, str | None]] = [
    (r"\bbnlp\b", "về NLP", None),
    (r"\btươi\s+tâm\s+đích\b", "tôi tâm đắc", None),
    (r"\b(?:tuv|tù v|gpu v)\s*ram\b", "GPU VRAM", "vram"),
    (r"\b(?:gờ\s*pê\s*u|gi\s*pi\s*iu)\b", "GPU", "gpu"),
    (r"\bvi\s*ram\b", "VRAM", "vram"),
    (r"\b(?:đếp\s*ốp\s*xì|đếp\s*ốp)\b", "DevOps", None),
    (r"\b(?:đọc\s*cơ|đóc\s*cơ)\s*phai\b", "Dockerfile", None),
    (r"\b(?:đọc\s*cơ|đóc\s*cơ)\s*căm\s*pâu\b", "Docker Compose", None),
    (r"\b(?:đọc\s*cơ|đóc\s*cơ)\s*ích\s*no\b", ".dockerignore", None),
    (r"\b(?:đọc\s*cơ|đóc\s*cơ)\s*lóc\b", "docker logs", None),
    (r"\b(?:đọc\s*cơ|đóc\s*cơ)\b", "Docker", None),
    (r"\b(?:man\s*ti\s*sờ\s*tây\s*biu)\b", "multi-stage build", None),
    (r"\b(?:bấy\s*i\s*mây)\b", "base image", None),
    (r"\b(?:gít\s*hắp\s*ắc\s*sần)\b", "GitHub Actions", None),
    (r"\b(?:gít\s*hắp\s*xi\s*cờ\s*rết)\b", "GitHub Secrets", None),
    (r"\b(?:gít\s*hắp)\b", "GitHub", None),
    (r"\b(?:xi\s*ai\s*xi\s*đi)\b", "CI/CD", None),
    (r"\b(?:a\s*gô\s*xi\s*đi)\b", "ArgoCD", None),
    (r"\b(?:gít\s*ốp)\b", "GitOps", None),
    (r"\b(?:te\s*ra\s*phom)\b", "Terraform", None),
    (r"\b(?:tờ\s*rai\s*vi)\b", "Trivy", None),
    (r"\b(?:pờ\s*rô\s*mê\s*thê\s*út)\b", "Prometheus", None),
    (r"\b(?:gờ\s*ra\s*pha\s*na)\b", "Grafana", None),
    (r"\b(?:en\s*gin\s*ích)\b", "Nginx", None),
    (r"\b(?:rì\s*vớt\s*pờ\s*róc\s*xi)\b", "Reverse Proxy", None),
    (r"\b(?:ây\s*đắp\s*liu\s*ét)\b", "AWS", None),
    (r"\b(?:i\s*xi\s*tu)\b", "EC2", None),
    (r"\b(?:ét\s*ét\s*hát)\b", "SSH", None),
    (r"\b(?:nốt\s*dây\s*ét)\b", "Node.js", None),
    (r"\b(?:phờ\s*lát\s*tơ)\b", "Flutter", None),
    (r"\b(?:phai\s*ơ\s*bây)\b", "Firebase", None),
    (r"\b(?:ét\s*qui\s*eo\s*lai)\b", "SQLite", None),
    (r"\b(?:két\s*nét\s*guốc\s*i\s*mây)\b", "cached_network_image", None),
    (r"\b(?:uốc\s*ma\s*nê\s*gơ)\b", "WorkManager", None),
    (r"\b(?:ai\s*đem\s*pô\s*tên\s*xi\s*ki)\b", "idempotency key", None),
    (r"\b(?:iu\s*iu\s*ai\s*đi)\b", "UUID", None),
    (r"\b(?:cu\s*bơ\s*nét\s*tít)\b", "Kubernetes", None),
    (r"\b(?:pai\s*lai)\b", "pipeline", None),
    (r"\b(?:pai\s*thơn|bi\s*thôn)\b", "Python", "python"),
    (r"\btitan\b", "Python", "python"),
    (r"\b(?:phát\s*ây\s*pi\s*ai|fast\s*ati)\b", "FastAPI", "fastapi"),
    (r"\b(?:ây\s*pi\s*ai|ati)\b", "API", "api"),
    (r"\b(?:lây\s*tần\s*xi|lấy\s*tần\s*xi)\b", "latency", "latency"),
    (r"\btối\s*ul\s+(?=latency\b)", "tối ưu ", None),
    (r"\btối\s*ưuize\b", "tối ưu", None),
    (r"\b(?:lre|rắc|rác)\b", "RAG", "rag"),
    (r"\b(?:làm\s+kết|làm\s+két)\b", "làm cache", "cache"),
    (r"\b(?:re\s*đít|rít\s*đít)\b", "Redis", None),
    (r"\b(?:pốt\s*gờ\s*rét\s*ét\s*qui\s*eo|pốt\s*gờ\s*rét)\b", "PostgreSQL", None),
    (r"\b(?:a\s*pi\s*ai\s*ki)\b", "API key", None),
    (r"\b(?:a\s*pi\s*ai)\b", "API", None),
    (r"\b(?:pi\s*ai\s*ai)\b", "PII", None),
    (r"\b(?:gạt\s*rêu)\b", "Guardrails", None),
    (r"\b(?:chăn\s*kinh)\b", "chunking", None),
    (r"\b(?:véc\s*tơ\s*đi\s*bi)\b", "Vector DB", None),
    (r"\b(?:ha\s*lu\s*xi\s*nây\s*sần)\b", "hallucination", None),
    (r"\b(?:ra\s*gát)\b", "RAGAS", None),
    (r"\b(?:phây\s*phun\s*nét)\b", "Faithfulness", None),
    (r"\b(?:pờ\s*rom\s*in\s*dếch\s*sần)\b", "Prompt Injection", None),
    (r"\b(?:ra\s*gờ)\b", "RAG", None),
    (r"\b(?:vi\s*eo\s*eo\s*em)\b", "vLLM", None),
    (r"\b(?:lo\s*ra)\b", "LoRA", "lora"),
    (r"\b(?:lây\s*tân\s*xi)\b", "latency", None),
    (r"\b(?:bê\s*đê\s*ép|pi\s*đi\s*ép)\b", "PDF", None),
    (r"\b(?:gờ\s*lô\s*bồ\s*lít)\b", "global list", None),
    (r"\b(?:chai\s*ít\s*xép\s*pát)\b", "try except pass", None),
    (r"\b(?:pắp\s*lích)\b", "public", None),
    (r"\b(?:xì\s*líp)\b", "sleep", None),
    (r"\b(?:sờ\s*trim\s*minh)\b", "streaming", None),
    (r"\b(?:sơ\s*kít\s*bờ\s*rếch\s*cơ)\b", "Circuit Breaker", None),
    (r"\b(?:mai\s*ét\s*qui\s*eo)\b", "MySQL", None),
    (r"\b(?:ét\s*qui\s*eo)\b", "SQL", None),
    (r"\bllm\s+logo\b", "LLM local", "llm"),
    (r"\b(?:ô\s*la\s*ma)\b", "Ollama", "ollama"),
    (r"\b(?:bi\s*em\s*hai\s*lăm)\b", "BM25", "bm25"),
    (r"\b(?:véc\s*tơ)\b", "Vector", "vector"),
    (r"\b(?:ây\s*dần)\b", "Agent", "agent"),
    (r"\b(?:chan\s*phom\s*mơ)\b", "Transformer", "transformer"),
    (r"\b(?:phây\s*ét)\b", "FAISS", "faiss"),
]

_WEB_REACT_CUES = re.compile(
    r"\b(?:frontend|phờ\s*răn\s*en|web|node\.?js|nốt\s*dây\s*ét|next\.?js|vite|html|css|"
    r"javascript|typescript|fullstack|devops|nginx|bán\s*hàng|giao\s*diện)\b",
    flags=re.IGNORECASE,
)
_AI_REACT_CUES = re.compile(
    r"\b(?:agent|ây\s*dần|a\s*gần|llm|rag|ra\s*gờ|reasoning|observation|óp\s*sơ\s*vây\s*sần|"
    r"ốp\s*sơ\s*vây\s*sần|tool|tuồn|tun|suy\s*luận|chatbot|ai\s*engineer)\b",
    flags=re.IGNORECASE,
)
_QUANT_CUES = re.compile(
    r"\b(?:quantization|lượng\s*tử|int4|fp16|ép\s*pê|llm|vllm|model|mô\s*đồ|gguf|awq|gptq)\b",
    flags=re.IGNORECASE,
)


@dataclass
class PostCorrectionResult:
    text: str
    latency_sec: float
    used_fallback: bool = False
    reason: str = ""


def _normalize_words(text: str) -> list[str]:
    return [w for w in re.sub(r"[^\w\s]", " ", (text or "").lower()).split() if w]


def _word_edit_distance(a: list[str], b: list[str]) -> int:
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[n][m]


def _apply_phonetic_it_map(text: str, context_keywords: str) -> str:
    """Sửa nhanh các lỗi phiên âm IT phổ biến theo từ khóa ngữ cảnh, không đụng từ tiếng Việt thường."""
    out = text
    ctx_lower = (context_keywords or "").lower()
    for pattern, repl, req_term in _PHONETIC_IT_RULES:
        if req_term is None or req_term in ctx_lower:
            out = re.sub(pattern, repl, out, flags=re.IGNORECASE)

    # Phân biệt ngữ cảnh đa ngành: ReAct (AI Agent) vs ReactJS (Frontend), và INT4 vs "in bốn" tiếng Việt
    combined_ctx = f"{out} {context_keywords or ''}"
    if re.search(r"\b(?:ri\s*ắc|rì\s*ác)\b", out, flags=re.IGNORECASE):
        has_ai_react = bool(_AI_REACT_CUES.search(combined_ctx))
        has_web_react = bool(_WEB_REACT_CUES.search(combined_ctx))
        react_target = "ReAct" if (has_ai_react and not has_web_react) else "ReactJS"
        out = re.sub(r"\b(?:ri\s*ắc|rì\s*ác)\b", react_target, out, flags=re.IGNORECASE)

    if re.search(r"\bin\s*bốn\b", out, flags=re.IGNORECASE) and _QUANT_CUES.search(combined_ctx):
        out = re.sub(r"\bin\s*bốn\b", "INT4", out, flags=re.IGNORECASE)

    return re.sub(r"\s+", " ", out).strip()


def _clean_llm_output(text: str) -> str:
    cleaned = (text or "").strip()
    cleaned = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", cleaned).strip()
    cleaned = re.sub(
        r"^(Bản đã sửa|Corrected|Output|Kết quả|Transcript)\s*:\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    cleaned = cleaned.strip('"').strip("'").strip()
    return cleaned


def _has_corrupted_mixed_token(text: str) -> bool:
    """Phát hiện từ ghép lỗi kiểu 'ưuize' (ký tự có dấu tiếng Việt dính liền hậu tố ASCII)."""
    for tok in re.findall(r"\S+", text or ""):
        if re.search(r"[^\x00-\x7f][a-z]{2,}$", tok) and re.search(r"(ize|ing|ed|tion)$", tok.lower()):
            return True
    return False


def _is_safe_llm_edit(base_text: str, candidate: str) -> tuple[bool, str]:
    """Kiểm tra bản sửa LLM: chặn hallucination, chèn prompt, đổi đại từ hoặc sửa quá tay."""
    if not candidate or "\n\n" in candidate or len(candidate) > max(40, int(len(base_text) * 1.6)):
        return False, "hallucination_or_empty"

    if len(base_text) >= 40 and len(candidate) < len(base_text) * 0.65:
        return False, "truncated"

    # Chặn chèn tiền tố kiểu "Giới thiệu bản thân ...:" không có ở câu gốc
    if ":" in candidate[:60] and ":" not in base_text[:60]:
        return False, "prompt_leak"

    if _has_corrupted_mixed_token(candidate):
        return False, "mixed_token_artifact"

    base_words = _normalize_words(base_text)
    cand_words = _normalize_words(candidate)
    if not base_words:
        return False, "empty_base"

    # Chặn tự ý đổi đại từ xưng hô tiếng Việt (nguyên nhân chính làm tăng WER)
    if "em" in base_words and "tôi" not in base_words and "tôi" in cand_words:
        return False, "pronoun_drift"
    if "dùng" in base_words and "sử" not in base_words and "sử" in cand_words and "dụng" in cand_words:
        return False, "style_rewrite"

    edit_ratio = _word_edit_distance(base_words, cand_words) / len(base_words)
    if edit_ratio > 0.35:
        return False, "excessive_edit"

    return True, "ok"


def correct_asr_text_detailed(
    raw_text: str,
    context_keywords: str = "AI Engineer, RAG, LLM, Python, FastAPI, Docker, Redis, Vector Database, Prompt Engineering, Agent, Machine Learning",
    last_question: str = "",
) -> PostCorrectionResult:
    """Sửa lỗi nhận dạng thuật ngữ IT (Code-Switching) 2 tầng: Phonetic Map + LLM local có Edit-Distance Guard."""
    t0 = time.perf_counter()
    if not raw_text or not raw_text.strip():
        return PostCorrectionResult(text=raw_text or "", latency_sec=0.0, used_fallback=False, reason="empty_input")

    # Tầng 1: chuẩn hóa thuật ngữ IT bị phiên âm tiếng Việt theo ngữ cảnh
    merged_ctx = f"{context_keywords}, {last_question}".strip(", ")
    base_text = _apply_phonetic_it_map(raw_text, merged_ctx)

    num_predict = min(256, max(96, len(base_text.split()) * 3 + 32))
    # Không đưa nguyên chuỗi câu hỏi vào prompt để tránh model 3B lặp lại câu hỏi vào đầu output
    user_prompt = (
        f"Thuật ngữ IT ngữ cảnh: {context_keywords}\n"
        f"Input: {base_text}\n"
        f"Output:"
    )

    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            allow_redirects=False, proxies={"http": "", "https": "", "all": ""},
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
            text=base_text,
            latency_sec=round(time.perf_counter() - t0, 2),
            used_fallback=True,
            reason="ollama_error",
        )

    is_safe, reason = _is_safe_llm_edit(base_text, corrected)
    if not is_safe:
        return PostCorrectionResult(
            text=base_text,
            latency_sec=round(time.perf_counter() - t0, 2),
            used_fallback=True,
            reason=reason,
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
