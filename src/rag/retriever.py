import json
import os
import re
from dataclasses import dataclass
import numpy as np
from rank_bm25 import BM25Okapi

from src.config import BASE_DIR

DEFAULT_QUESTION_BANK = os.path.join(BASE_DIR, "data", "question_bank.json")
# Model đa ngữ nhẹ chạy CPU (~120MB RAM), hỗ trợ tốt tiếng Việt + tiếng Anh, không chiếm 6GB VRAM GPU
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

KNOWN_TECH_TERMS = [
    "AI Engineer", "Machine Learning", "Deep Learning", "Natural Language Processing",
    "Prompt Engineering", "Context Engineering",
    "Hybrid Search", "Cross-Encoder", "Bi-Encoder", "Self-Attention", "Fine-tuning", "KV Cache",
    "Agent Memory", "Multi-Agent", "Code-Switching", "System Design", "Microservices",
    "FlashAttention", "PagedAttention", "Speculative Decoding", "GraphRAG", "Chain-of-Thought",
    "Continuous Batching", "Semantic Cache", "Circuit Breaker", "Rate Limiting", "Metadata Filtering",
    "Prompt Injection", "LLM-as-a-Judge", "A/B Testing", "Shadow Deployment", "Model Routing",
    "RAG", "RAG 2.0", "RAGAS", "DeepEval", "LLM", "NLP", "ASR", "STT", "TTS", "VAD", "WER", "CER", "BM25", "RRF",
    "Python", "FastAPI", "PyTorch", "TensorFlow", "Docker", "Kubernetes", "Redis", "PostgreSQL", "pgvector",
    "MongoDB", "SQL", "SQLAlchemy", "Pytest", "FAISS", "ChromaDB", "Qdrant", "Milvus", "HNSW", "IVF",
    "LangChain", "LangGraph", "Ollama", "Whisper", "Piper", "Kafka", "Celery", "Ray", "ONNX", "TensorRT",
    "DevOps", "CI/CD", "Terraform", "AWS", "EC2", "SSH", "ArgoCD", "GitOps", "GitHub Actions",
    "GitHub Secrets", "Dockerfile", "Docker Compose", "Trivy", "Prometheus", "Grafana", "Loki",
    "Helm", "Nginx", "Reverse Proxy", "IaC", "ReactJS", "Node.js", "Next.js", "Frontend", "Backend",
    "Flutter", "Dart", "SQLite", "Firebase", "WorkManager", "REST API",
    "Transformer", "LoRA", "QLoRA", "GGUF", "AWQ", "GPTQ", "Quantization", "Reranker", "Chunking", "Embedding",
    "Vector", "API", "REST", "gRPC", "SSE", "WebSocket", "Git", "Linux", "CUDA", "VRAM", "Async", "Chatbot",
    "Agent", "ReAct", "Pydantic", "vLLM", "MCP", "HyDE", "RBAC", "MLOps", "ETL", "PII", "TTFT", "Guardrails",
    "Observability",
]


_DEVOPS_TOPICS = {
    "CI/CD & GitOps",
    "Kubernetes & Containers",
    "Infrastructure as Code",
    "DevSecOps & Cloud Security",
    "Observability & Monitoring",
}
_BACKEND_TOPICS = _DEVOPS_TOPICS | {"Python & Backend", "AI System Design"}
_AI_TOPICS = {
    "RAG",
    "LLM",
    "AI Agent",
    "Prompt Engineering",
    "Machine Learning",
    "Speech & Audio",
    "LLM & RAG Evaluation",
    "Data & Vector DB",
    "MLOps & Serving",
    "AI System Design",
    "Python & Backend",
}


def get_role_allowed_topics(role_topic: str) -> set[str] | None:
    """Khoanh vùng các chủ đề hợp lệ theo vị trí ứng tuyển để tránh lẫn ngành (vd: DevOps không bị hỏi RAG)."""
    low = (role_topic or "").lower()
    if not low.strip():
        return None
    has_ai = bool(re.search(r"\b(ai|ml|machine learning|llm|rag|nlp|data scientist|speech|mlops)\b", low))
    has_devops = bool(re.search(r"\b(devops|sre|cloud|infra|platform|sysadmin|kubernetes|k8s|terraform)\b", low))
    has_backend = bool(re.search(r"\b(backend|python|fastapi|software engineer|fullstack|web)\b", low))

    if has_devops and not has_ai:
        return set(_DEVOPS_TOPICS)
    if has_backend and not has_ai:
        return set(_BACKEND_TOPICS)
    if has_ai and has_devops:
        return set(_AI_TOPICS | _DEVOPS_TOPICS)
    if has_ai:
        return set(_AI_TOPICS)
    return None


def is_role_in_bank(role_topic: str) -> bool:
    """Kiểm tra vị trí ứng tuyển có nằm trong phạm vi chuyên ngành của kho câu hỏi RAG hay không."""
    if not (role_topic or "").strip():
        return True
    return get_role_allowed_topics(role_topic) is not None


@dataclass
class QuestionItem:
    id: str
    topic: str
    difficulty: str
    question: str
    expected_points: list[str]
    keywords: list[str]
    score: float = 0.0


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", (text or "").lower())


def extract_tech_keywords(
    text: str,
    extra_keywords: list[str] | None = None,
    max_keywords: int = 15,
) -> list[str]:
    """Trích xuất danh sách thuật ngữ IT chuẩn hóa, loại trùng lặp, giữ nguyên thứ tự ưu tiên."""
    found: list[str] = []
    seen: set[str] = set()

    def _add(term: str) -> None:
        clean = term.strip()
        if not clean:
            return
        key = clean.lower()
        if key not in seen:
            seen.add(key)
            found.append(clean)

    for kw in (extra_keywords or []):
        if isinstance(kw, str):
            _add(kw)

    src = text or ""
    src_lower = src.lower()
    is_web_ctx = bool(
        re.search(r"\b(?:frontend|web|node\.?js|next\.?js|html|css|javascript|typescript|fullstack|devops|nginx)\b", src_lower)
    )
    is_ai_agent_ctx = bool(
        re.search(r"\b(?:agent|llm|rag|reasoning|observation|tool|prompt|chatbot)\b", src_lower)
    )
    is_speech_ctx = bool(
        re.search(r"\b(?:whisper|stt|tts|vad|wer|cer|audio|speech|giọng nói|âm thanh)\b", src_lower)
    )

    for term in KNOWN_TECH_TERMS:
        if term == "ReAct":
            if re.search(r"\bReAct\b", src):
                _add("ReAct")
            elif re.search(r"\breact\b", src, flags=re.IGNORECASE):
                if is_ai_agent_ctx and not is_web_ctx:
                    _add("ReAct")
                else:
                    _add("ReactJS")
            continue
        if term == "ASR":
            if re.search(r"\bASR\b", src) and (is_speech_ctx or "attack success rate" not in src_lower):
                _add("ASR")
            continue
        if re.search(r"\b" + re.escape(term) + r"\b", src, flags=re.IGNORECASE):
            _add(term)

    return found[:max_keywords]


class HybridQuestionRetriever:
    """RAG 2.0: Hybrid Search (BM25 + Dense Multilingual Embedding trên CPU) + RRF + Lightweight Lexical Reranker."""

    def __init__(self, bank_path: str = DEFAULT_QUESTION_BANK):
        with open(bank_path, "r", encoding="utf-8") as f:
            raw_items = json.load(f)

        self.items: list[QuestionItem] = [QuestionItem(**item) for item in raw_items]
        self.corpus_texts = [
            f"{it.topic} {it.difficulty} {it.question} {' '.join(it.keywords)} {' '.join(it.expected_points)}"
            for it in self.items
        ]
        self.bm25 = BM25Okapi([_tokenize(t) for t in self.corpus_texts]) if self.items else None
        self._embedder = None
        self._doc_embeddings: np.ndarray | None = None
        self.dense_available: bool = True

    def _ensure_embeddings(self) -> None:
        if self._embedder is not None or not self.dense_available or not self.items:
            return
        try:
            from sentence_transformers import SentenceTransformer

            try:
                self._embedder = SentenceTransformer(
                    EMBEDDING_MODEL_NAME, device="cpu", local_files_only=True
                )
            except Exception:
                self._embedder = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")
            self._doc_embeddings = self._embedder.encode(
                self.corpus_texts, normalize_embeddings=True, show_progress_bar=False
            )
        except Exception:
            self.dense_available = False
            self._embedder = None
            self._doc_embeddings = None

    def warmup(self) -> bool:
        """Nạp sẵn model embedding và vector hóa kho câu hỏi trước khi đo độ trễ truy vấn."""
        self._ensure_embeddings()
        return self.dense_available and self._doc_embeddings is not None

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        exclude_ids: set[str] | None = None,
        rrf_k: int = 60,
        mode: str = "hybrid",
        target_level: str | None = None,
        allowed_topics: set[str] | None = None,
    ) -> list[QuestionItem]:
        """Truy xuất top-k câu hỏi theo chế độ: 'bm25' | 'dense' | 'hybrid' (RRF + Lightweight Lexical Reranker)."""
        if not self.items or top_k <= 0:
            return []

        exclude_ids = exclude_ids or set()
        allowed_lower = {t.lower() for t in allowed_topics} if allowed_topics else None
        if allowed_lower and not any(it.topic.lower() in allowed_lower for it in self.items):
            allowed_lower = None
        q_clean = (query or "").strip() or "AI Engineer RAG LLM Python"
        q_tokens = _tokenize(q_clean)
        q_token_set = set(q_tokens)
        mode_norm = (mode or "hybrid").lower()

        diff_weights: dict[str, float] | None = None
        if target_level:
            from src.agents.memory import LEVEL_PROFILES, normalize_candidate_level

            norm_lvl = normalize_candidate_level(target_level)
            if norm_lvl in LEVEL_PROFILES:
                diff_weights = LEVEL_PROFILES[norm_lvl]["difficulty_weights"]

        def _weight(idx: int) -> float:
            if not diff_weights:
                return 1.0
            return float(diff_weights.get(self.items[idx].difficulty, 1.0))

        def _is_eligible(idx: int) -> bool:
            item = self.items[idx]
            if item.id in exclude_ids:
                return False
            if allowed_lower is not None and item.topic.lower() not in allowed_lower:
                return False
            return True

        if mode_norm == "bm25":
            bm25_scores = self.bm25.get_scores(q_tokens) if self.bm25 else np.zeros(len(self.items))
            ranked = [
                (int(idx), float(bm25_scores[idx]) * _weight(int(idx)))
                for idx in range(len(self.items))
                if _is_eligible(int(idx))
            ]
            ranked.sort(key=lambda pair: pair[1], reverse=True)
            return self._pack_results(ranked[:top_k])

        if mode_norm == "dense":
            self._ensure_embeddings()
            if not (self.dense_available and self._embedder is not None and self._doc_embeddings is not None):
                return self.retrieve(
                    q_clean,
                    top_k=top_k,
                    exclude_ids=exclude_ids,
                    rrf_k=rrf_k,
                    mode="bm25",
                    target_level=target_level,
                    allowed_topics=allowed_topics,
                )
            q_emb = self._embedder.encode([q_clean], normalize_embeddings=True, show_progress_bar=False)[0]
            dense_scores = np.dot(self._doc_embeddings, q_emb)
            ranked = [
                (int(idx), float(dense_scores[idx]) * _weight(int(idx)))
                for idx in range(len(self.items))
                if _is_eligible(int(idx))
            ]
            ranked.sort(key=lambda pair: pair[1], reverse=True)
            return self._pack_results(ranked[:top_k])

        # 1. BM25 sparse ranking
        bm25_scores = self.bm25.get_scores(q_tokens) if self.bm25 else np.zeros(len(self.items))
        bm25_ranks = np.argsort(-bm25_scores)

        rrf_scores: dict[int, float] = {}
        for rank, idx in enumerate(bm25_ranks):
            rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (rrf_k + rank + 1)

        # 2. Dense multilingual ranking trên CPU (nếu khả dụng offline)
        self._ensure_embeddings()
        if self.dense_available and self._embedder is not None and self._doc_embeddings is not None:
            q_emb = self._embedder.encode([q_clean], normalize_embeddings=True, show_progress_bar=False)[0]
            dense_scores = np.dot(self._doc_embeddings, q_emb)
            dense_ranks = np.argsort(-dense_scores)
            for rank, idx in enumerate(dense_ranks):
                rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (rrf_k + rank + 1)

        # 3. Lightweight Lexical Reranker trên top candidates (RRF + exact keyword overlap boost)
        eligible_keys = [i for i in rrf_scores.keys() if _is_eligible(i)]
        cand_limit = min(len(eligible_keys), max(top_k * 3, 20))
        top_candidates = sorted(eligible_keys, key=lambda i: rrf_scores[i], reverse=True)[:cand_limit]

        reranked: list[tuple[int, float]] = []
        max_rrf = max((rrf_scores[i] for i in top_candidates), default=1.0) or 1.0
        for idx in top_candidates:
            item = self.items[idx]
            kw_tokens = set(_tokenize(" ".join(item.keywords) + " " + item.topic))
            overlap = len(q_token_set & kw_tokens) / max(len(kw_tokens), 1)
            final_score = (0.8 * (rrf_scores[idx] / max_rrf) + 0.2 * overlap) * _weight(idx)
            reranked.append((idx, final_score))

        reranked.sort(key=lambda pair: pair[1], reverse=True)
        return self._pack_results(reranked[:top_k])

    def _pack_results(self, ranked_pairs: list[tuple[int, float]]) -> list[QuestionItem]:
        results: list[QuestionItem] = []
        for idx, score in ranked_pairs:
            item = self.items[idx]
            results.append(
                QuestionItem(
                    id=item.id,
                    topic=item.topic,
                    difficulty=item.difficulty,
                    question=item.question,
                    expected_points=item.expected_points,
                    keywords=item.keywords,
                    score=round(score, 4),
                )
            )
        return results
