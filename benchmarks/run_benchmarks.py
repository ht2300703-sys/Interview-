import argparse
import json
import os
import statistics
import time
from datetime import datetime

from benchmarks.wer_utils import compute_keyword_recall, compute_wer
from src.agents.evaluator import evaluate_interview_structured
from src.agents.interviewer import InterviewerAgent
from src.agents.memory import InterviewMemory, TurnRecord
from src.audio.post_correction import correct_asr_text_detailed
from src.audio.stt import transcribe_audio, unload_whisper_model
from src.audio.tts import text_to_speech
from src.config import BASE_DIR, WHISPER_MODEL, TTS_ENGINE
from src.rag.retriever import HybridQuestionRetriever

# 15 mẫu kiểm thử đa dạng (12 Việt-Anh Code-Switching + 3 tiếng Anh)
# Để chạy trên audio thu âm người thật, truyền --manifest <file.json>
TEST_UTTERANCES = [
    {
        "id": "vi_en_01",
        "reference": "Em dùng RAG kết hợp BM25 và Vector Search để giảm hallucination cho LLM.",
        "it_terms": ["RAG", "BM25", "Vector", "hallucination", "LLM"],
        "context": "AI Engineer, RAG, BM25, Vector Search, hallucination, LLM",
        "language": "vi",
    },
    {
        "id": "vi_en_02",
        "reference": "Hệ thống dùng FastAPI với Python và Docker để triển khai backend nhanh hơn.",
        "it_terms": ["FastAPI", "Python", "Docker", "backend"],
        "context": "Python, FastAPI, Docker, Backend",
        "language": "vi",
    },
    {
        "id": "vi_en_03",
        "reference": "Em sử dụng Redis làm cache để tối ưu latency khi gọi API.",
        "it_terms": ["Redis", "cache", "latency", "API"],
        "context": "Redis, Cache, Latency, API",
        "language": "vi",
    },
    {
        "id": "vi_en_04",
        "reference": "Để chạy LLM local trên GPU VRAM nhỏ em dùng Quantization với Ollama.",
        "it_terms": ["LLM", "GPU", "VRAM", "Quantization", "Ollama"],
        "context": "LLM, GPU, VRAM, Quantization, Ollama",
        "language": "vi",
    },
    {
        "id": "vi_en_05",
        "reference": "Trong AI Agent em dùng Episodic Memory để ghi nhớ lịch sử phỏng vấn.",
        "it_terms": ["AI Agent", "Episodic Memory"],
        "context": "AI Agent, Episodic Memory, Context Engineering",
        "language": "vi",
    },
    {
        "id": "vi_en_06",
        "reference": "Em áp dụng Reciprocal Rank Fusion để gộp điểm BM25 và Dense Embedding.",
        "it_terms": ["Reciprocal Rank Fusion", "BM25", "Dense", "Embedding"],
        "context": "RAG 2.0, Reciprocal Rank Fusion, RRF, BM25, Dense Embedding",
        "language": "vi",
    },
    {
        "id": "vi_en_07",
        "reference": "Cross-Encoder giúp tăng độ chính xác xếp hạng nhưng tốn latency hơn Bi-Encoder.",
        "it_terms": ["Cross-Encoder", "latency", "Bi-Encoder"],
        "context": "Reranker, Cross-Encoder, Bi-Encoder, Latency",
        "language": "vi",
    },
    {
        "id": "vi_en_08",
        "reference": "Khi fine-tune mô hình lớn em chọn LoRA và QLoRA để tiết kiệm VRAM.",
        "it_terms": ["fine-tune", "LoRA", "QLoRA", "VRAM"],
        "context": "Fine-tune, LoRA, QLoRA, VRAM, Quantization",
        "language": "vi",
    },
    {
        "id": "vi_en_09",
        "reference": "Em dùng Pydantic để kiểm tra Structured Output dạng JSON từ Ollama.",
        "it_terms": ["Pydantic", "Structured Output", "JSON", "Ollama"],
        "context": "Pydantic, Structured Output, JSON, Ollama",
        "language": "vi",
    },
    {
        "id": "vi_en_10",
        "reference": "Silero VAD giúp lọc khoảng lặng trước khi đưa audio vào Whisper.",
        "it_terms": ["Silero VAD", "audio", "Whisper"],
        "context": "Silero VAD, VAD, Whisper, Audio, ASR",
        "language": "vi",
    },
    {
        "id": "vi_en_11",
        "reference": "Để tránh Data Leakage em luôn tách train và test trước khi fit Pipeline.",
        "it_terms": ["Data Leakage", "Pipeline"],
        "context": "Machine Learning, Data Leakage, Cross-Validation, Pipeline",
        "language": "vi",
    },
    {
        "id": "vi_en_12",
        "reference": "Em dùng FAISS kết hợp Metadata Filtering để lọc quyền truy cập theo vai trò.",
        "it_terms": ["FAISS", "Metadata Filtering"],
        "context": "FAISS, Metadata Filtering, RBAC, Vector Database",
        "language": "vi",
    },
    {
        "id": "en_01",
        "reference": "Hybrid search combines BM25 and dense vector retrieval using RRF to improve recall.",
        "it_terms": ["Hybrid search", "BM25", "RRF", "recall"],
        "context": "Hybrid Search, BM25, Vector, RRF, Recall",
        "language": "en",
    },
    {
        "id": "en_02",
        "reference": "KV cache stores previous key and value tensors to reduce autoregressive decoding latency.",
        "it_terms": ["KV cache", "decoding", "latency"],
        "context": "KV Cache, Transformer, Decoding, Latency",
        "language": "en",
    },
    {
        "id": "en_03",
        "reference": "In Python backend services async await improves concurrency for IO bound API calls.",
        "it_terms": ["Python", "async", "API"],
        "context": "Python, Backend, Async, API, FastAPI",
        "language": "en",
    },
]

# 15 truy vấn có nhãn ground-truth để đo Recall@5 và MRR@5 cho BM25 vs Dense vs Hybrid
RAG_EVAL_QUERIES = [
    {"query": "Hybrid Search BM25 Dense Vector RRF tăng Recall", "relevant_ids": {"rag_02", "rag_08"}},
    {"query": "Cross-Encoder Bi-Encoder Reranker độ trễ RAG 2.0", "relevant_ids": {"rag_03", "rag_11"}},
    {"query": "Chiến lược chunking overlap tài liệu có bảng biểu", "relevant_ids": {"rag_04"}},
    {"query": "Đánh giá hệ thống RAG định lượng RAGAS Faithfulness MRR", "relevant_ids": {"rag_05"}},
    {"query": "Phân quyền truy cập tài liệu RBAC lọc metadata Vector DB", "relevant_ids": {"rag_10", "rag_14"}},
    {"query": "KV Cache Prefill Decode tối ưu độ trễ inference LLM", "relevant_ids": {"llm_02", "llm_10"}},
    {"query": "Quantization INT4 GGUF chạy LLM local trên GPU VRAM nhỏ", "relevant_ids": {"llm_03", "llm_08"}},
    {"query": "Fine-tuning LoRA QLoRA tiết kiệm tham số huấn luyện", "relevant_ids": {"llm_04", "llm_08"}},
    {"query": "FlashAttention PagedAttention vLLM phục vụ nhiều request", "relevant_ids": {"llm_11", "llm_12"}},
    {"query": "AI Agent ReAct Tool Calling và bộ nhớ Episodic Memory", "relevant_ids": {"agent_01", "agent_02", "agent_05"}},
    {"query": "Multi-Agent Context Rot Pydantic Guardrails vòng lặp", "relevant_ids": {"agent_03", "agent_07", "agent_10"}},
    {"query": "Prompt Injection bảo vệ hệ thống và Structured Output JSON", "relevant_ids": {"prompt_03", "prompt_04"}},
    {"query": "Overfitting Imbalanced Dataset F1-score Data Leakage", "relevant_ids": {"ml_01", "ml_02", "ml_05"}},
    {"query": "Python async await GIL FastAPI Redis cache Docker", "relevant_ids": {"python_01", "python_02", "python_03", "python_04"}},
    {"query": "Whisper Code-Switching WER Silero VAD Post-Correction Piper TTS", "relevant_ids": {"audio_01", "audio_02", "audio_06", "audio_07"}},
]

# 3 hồ sơ ứng viên ở 3 mức năng lực (Tốt / Trung bình / Yếu) để kiểm chứng khả năng phân tách điểm Rubric
RUBRIC_TIERS = {
    "strong": [
        TurnRecord(
            question="Sự khác nhau giữa Hybrid Search và Dense Vector Search thuần túy trong RAG là gì?",
            answer_raw="Dense search hiểu ngữ nghĩa tốt nhưng hay trượt từ khóa chính xác như mã lỗi hay tên thuật ngữ IT. Em kết hợp BM25 để bắt exact match rồi gộp bằng Reciprocal Rank Fusion RRF 1/(k+rank), sau đó thêm reranker để tăng Recall và giảm hallucination.",
            answer_corrected="Dense search hiểu ngữ nghĩa tốt nhưng hay trượt từ khóa chính xác như mã lỗi hay tên thuật ngữ IT. Em kết hợp BM25 để bắt exact match rồi gộp bằng Reciprocal Rank Fusion RRF 1/(k+rank), sau đó thêm reranker để tăng Recall và giảm hallucination.",
            wpm=132.0,
            filler_count=0,
            duration_sec=14.0,
            pause_ratio=0.11,
            topic="RAG",
            question_id="rag_02",
        ),
        TurnRecord(
            question="Quantization hoạt động thế nào khi chạy LLM local trên GPU VRAM nhỏ?",
            answer_raw="Quantization đưa trọng số từ FP16 xuống INT8 hoặc 4-bit GGUF giúp giảm 2 đến 4 lần VRAM và tăng memory bandwidth ở bước decode. Trên GPU 6GB em dùng model 3B quantized cùng KV cache hợp lý để giữ latency dưới 2 giây và chấp nhận đánh đổi nhỏ về perplexity.",
            answer_corrected="Quantization đưa trọng số từ FP16 xuống INT8 hoặc 4-bit GGUF giúp giảm 2 đến 4 lần VRAM và tăng memory bandwidth ở bước decode. Trên GPU 6GB em dùng model 3B quantized cùng KV cache hợp lý để giữ latency dưới 2 giây và chấp nhận đánh đổi nhỏ về perplexity.",
            wpm=128.0,
            filler_count=1,
            duration_sec=16.0,
            pause_ratio=0.13,
            topic="LLM",
            question_id="llm_03",
        ),
    ],
    "average": [
        TurnRecord(
            question="Sự khác nhau giữa Hybrid Search và Dense Vector Search thuần túy trong RAG là gì?",
            answer_raw="À thì Hybrid Search là kết hợp tìm theo từ khóa với vector search để tìm tài liệu chính xác hơn cho chatbot RAG.",
            answer_corrected="À thì Hybrid Search là kết hợp tìm theo từ khóa với vector search để tìm tài liệu chính xác hơn cho chatbot RAG.",
            wpm=105.0,
            filler_count=3,
            duration_sec=10.5,
            pause_ratio=0.24,
            topic="RAG",
            question_id="rag_02",
        ),
        TurnRecord(
            question="Quantization hoạt động thế nào khi chạy LLM local trên GPU VRAM nhỏ?",
            answer_raw="Ờm em nhớ Quantization là nén model nhỏ lại cho nhẹ RAM hơn để chạy trên máy cá nhân bằng Ollama, còn chi tiết bit thì em chưa làm sâu.",
            answer_corrected="Ờm em nhớ Quantization là nén model nhỏ lại cho nhẹ RAM hơn để chạy trên máy cá nhân bằng Ollama, còn chi tiết bit thì em chưa làm sâu.",
            wpm=98.0,
            filler_count=4,
            duration_sec=12.0,
            pause_ratio=0.28,
            topic="LLM",
            question_id="llm_03",
        ),
    ],
    "weak": [
        TurnRecord(
            question="Sự khác nhau giữa Hybrid Search và Dense Vector Search thuần túy trong RAG là gì?",
            answer_raw="Ờm à cái này em chưa rõ lắm, hình như đều là tìm kiếm trên mạng thôi ạ.",
            answer_corrected="Ờm à cái này em chưa rõ lắm, hình như đều là tìm kiếm trên mạng thôi ạ.",
            wpm=68.0,
            filler_count=6,
            duration_sec=9.0,
            pause_ratio=0.46,
            topic="RAG",
            question_id="rag_02",
        ),
        TurnRecord(
            question="Quantization hoạt động thế nào khi chạy LLM local trên GPU VRAM nhỏ?",
            answer_raw="À em không biết thuật ngữ này, em chỉ gọi API sẵn nên chưa cấu hình bao giờ.",
            answer_corrected="À em không biết thuật ngữ này, em chỉ gọi API sẵn nên chưa cấu hình bao giờ.",
            wpm=72.0,
            filler_count=5,
            duration_sec=8.5,
            pause_ratio=0.42,
            topic="LLM",
            question_id="llm_03",
        ),
    ],
}


def compute_rag_metrics(retriever: HybridQuestionRetriever, mode: str, top_k: int = 5) -> dict:
    """Đo Recall@K, MRR@K và thời gian truy vấn ấm (warm query ms) trên tập truy vấn có nhãn."""
    recalls: list[float] = []
    mrrs: list[float] = []
    latencies_ms: list[float] = []

    for case in RAG_EVAL_QUERIES:
        t0 = time.perf_counter()
        results = retriever.retrieve(case["query"], top_k=top_k, mode=mode)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        got_ids = [r.id for r in results]
        rel = case["relevant_ids"]
        hit_count = sum(1 for qid in got_ids if qid in rel)
        recalls.append(hit_count / max(len(rel), 1))

        rr = 0.0
        for rank, qid in enumerate(got_ids, 1):
            if qid in rel:
                rr = 1.0 / rank
                break
        mrrs.append(rr)

    return {
        "mode": mode,
        "recall_at_k": round(statistics.mean(recalls), 4),
        "mrr_at_k": round(statistics.mean(mrrs), 4),
        "warm_query_ms": round(statistics.mean(latencies_ms), 2),
    }


def benchmark_rag(top_k: int = 5) -> dict:
    """Chạy benchmark RAG 2.0 độc lập (tách riêng cold-load và warm latency, so sánh BM25 vs Dense vs Hybrid)."""
    retriever = HybridQuestionRetriever()
    t_cold = time.perf_counter()
    dense_ok = retriever.warmup()
    cold_load_sec = round(time.perf_counter() - t_cold, 3)

    modes = ["bm25", "dense", "hybrid"] if dense_ok else ["bm25", "hybrid"]
    comparison = {}
    for mode in modes:
        result = compute_rag_metrics(retriever, mode=mode, top_k=top_k)
        label = "sparse_rerank" if mode == "hybrid" and not dense_ok else mode
        result["mode"] = label
        comparison[label] = result
    rel = set().union(*(q["relevant_ids"] for q in RAG_EVAL_QUERIES))
    topics = {q.topic for q in retriever.items if q.id in rel}
    if rel - {q.id for q in retriever.items}:
        raise ValueError("Có nhãn truy vấn không thuộc kho câu hỏi.")
    return {
        "question_bank_size": len(retriever.items),
        "topics_total": len({q.topic for q in retriever.items}),
        "topics_with_relevance_labels": sorted(topics),
        "distinct_relevant_ids": len(rel),
        "eval_queries": len(RAG_EVAL_QUERIES),
        "top_k": top_k,
        "dense_available": dense_ok,
        "cold_load_sec": cold_load_sec,
        "modes": comparison,
    }


def _load_audio_dataset(manifest_path: str | None, audio_dir: str) -> tuple[list[dict], str]:
    """Nạp dataset audio thật từ manifest.json hoặc tổng hợp 15 mẫu Piper TTS nếu chưa có audio thật."""
    if manifest_path:
        with open(manifest_path, "r", encoding="utf-8") as f:
            rows = json.load(f)
        return rows, f"Audio thu âm thật từ manifest: {manifest_path} ({len(rows)} mẫu)."

    os.makedirs(audio_dir, exist_ok=True)
    items = []
    for u in TEST_UTTERANCES:
        wav_out = os.path.join(audio_dir, f"{u['id']}.wav")
        if not os.path.exists(wav_out):
            tmp_wav, _ = text_to_speech(u["reference"], engine="piper")
            os.replace(tmp_wav, wav_out)
        items.append({**u, "wav_path": wav_out})
    return items, f"Audio kiểm thử tổng hợp cục bộ bằng Piper TTS ({len(items)} mẫu; dùng --manifest để chạy audio người thật)."


def run_all_benchmarks(
    output_dir: str,
    manifest_path: str | None = None,
    asr_models: list[str] | None = None,
    rag_only: bool = False,
    rubric_k: int = 3,
    rubric_temp: float = 0.2,
) -> dict:
    os.makedirs(output_dir, exist_ok=True)
    rag_summary = benchmark_rag(top_k=5)

    if rag_only:
        summary = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "rag": rag_summary,
        }
        with open(os.path.join(output_dir, "rag_benchmark.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        return summary

    audio_dir = os.path.join(output_dir, "synthetic_piper")
    dataset, audio_note = _load_audio_dataset(manifest_path, audio_dir)
    models_to_eval = asr_models or [WHISPER_MODEL]

    # 1. ASR WER & IT Term Recall across requested Whisper models + Post-Correction
    asr_by_model: dict[str, dict] = {}
    primary_stt_latencies: list[float] = []
    primary_corr_latencies: list[float] = []

    for m_name in models_to_eval:
        unload_whisper_model()
        rows = []
        stt_lats, corr_lats = [], []
        # Warm-up 1 lượt
        _ = transcribe_audio(dataset[0]["wav_path"], language=dataset[0].get("language", "vi"), model_name=m_name)

        for item in dataset:
            lang = item.get("language", "vi")
            stt = transcribe_audio(
                item["wav_path"],
                language=lang,
                hotwords=item["context"].replace(",", " "),
                model_name=m_name,
            )
            if stt.status != "ok":
                raise RuntimeError(f"ASR {m_name} / {item['id']}: {stt.status}. Không tính điểm cho lượt lỗi.")
            corr = correct_asr_text_detailed(stt.text, context_keywords=item["context"])
            stt_lats.append(stt.latency_sec)
            corr_lats.append(corr.latency_sec)
            rows.append(
                {
                    "id": item["id"],
                    "language": lang,
                    "reference": item["reference"],
                    "raw_asr": stt.text,
                    "corrected_asr": corr.text,
                    "corr_fallback": corr.used_fallback,
                    "corr_reason": corr.reason,
                    "wer_raw": compute_wer(item["reference"], stt.text),
                    "wer_corrected": compute_wer(item["reference"], corr.text),
                    "kw_recall_raw": compute_keyword_recall(item["it_terms"], stt.text),
                    "kw_recall_corrected": compute_keyword_recall(item["it_terms"], corr.text),
                    "stt_latency": stt.latency_sec,
                    "corr_latency": corr.latency_sec,
                }
            )

        asr_by_model[m_name] = {
            "mean_wer_raw": round(statistics.mean(r["wer_raw"] for r in rows), 4),
            "mean_wer_corrected": round(statistics.mean(r["wer_corrected"] for r in rows), 4),
            "mean_kw_recall_raw": round(statistics.mean(r["kw_recall_raw"] for r in rows), 4),
            "mean_kw_recall_corrected": round(statistics.mean(r["kw_recall_corrected"] for r in rows), 4),
            "stt_mean_sec": round(statistics.mean(stt_lats), 2),
            "corr_mean_sec": round(statistics.mean(corr_lats), 2),
            "rows": rows,
        }
        primary_stt_latencies = stt_lats
        primary_corr_latencies = corr_lats

    primary_model = models_to_eval[-1]

    # 2. LLM + TTS Latency (3 lượt mẫu)
    retriever = HybridQuestionRetriever()
    retriever.warmup()
    qs = retriever.retrieve("AI Engineer RAG LLM Python Docker Redis", top_k=5)
    agent = InterviewerAgent("AI Engineer")
    agent.reset("AI Engineer", planned_questions=qs)
    llm_latencies, tts_latencies = [], []
    for item in dataset[:3]:
        old_question = agent.memory.current_question
        reply, l_lat = agent.respond(item["reference"])
        agent.record_turn(old_question.question if old_question else "Giới thiệu",
                          item["reference"], item["reference"], 0, 0, 0,
                          answered_question=old_question)
        _, t_lat = text_to_speech(reply)
        llm_latencies.append(l_lat)
        tts_latencies.append(t_lat)

    # 3. Rubric Discrimination & Consistency (3 mức Tốt/TB/Yếu x K runs, temperature > 0)
    rubric_by_tier: dict[str, dict] = {}
    for tier_name, tier_turns in RUBRIC_TIERS.items():
        mem = InterviewMemory(role_topic="AI Engineer")
        mem.turns = list(tier_turns)
        runs = []
        for _ in range(rubric_k):
            ev = evaluate_interview_structured(mem, temperature=rubric_temp)
            runs.append(
                {
                    "overall": ev.overall_score,
                    "technical_accuracy": ev.technical_accuracy.score,
                    "technical_depth": ev.technical_depth.score,
                    "problem_solving": ev.problem_solving.score,
                    "communication_voice": ev.communication_voice.score,
                    "used_fallback": ev.used_fallback,
                    "latency_sec": ev.latency_sec,
                }
            )
        valid = [r for r in runs if not r["used_fallback"]]
        scores = [r["overall"] for r in valid]
        rubric_by_tier[tier_name] = {
            "runs": runs,
            "valid_json_rate": round(len(valid) / len(runs), 2),
            "overall_mean": round(statistics.mean(scores), 2) if scores else None,
            "overall_std": round(statistics.pstdev(scores), 3) if scores else None,
            "overall_range": round(max(scores) - min(scores), 2) if scores else None,
        }

    enough = all(t["overall_mean"] is not None for t in rubric_by_tier.values())
    monotonic_ok = (
        rubric_by_tier["strong"]["overall_mean"]
        > rubric_by_tier["average"]["overall_mean"]
        > rubric_by_tier["weak"]["overall_mean"]
    ) if enough else None
    rank_mode = "hybrid" if rag_summary["dense_available"] else "sparse_rerank"
    hybrid_warm_sec = round(rag_summary["modes"][rank_mode]["warm_query_ms"] / 1000.0, 4)

    summary = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "note": audio_note,
        "primary_asr_model": primary_model,
        "asr_by_model": asr_by_model,
        "asr": asr_by_model[primary_model],
        "rag": rag_summary,
        "latency_sec": {
            "rag_cold_load": rag_summary["cold_load_sec"],
            "rag_mode": rank_mode,
            "rag_warm_query_ms": rag_summary["modes"][rank_mode]["warm_query_ms"],
            "stt_mean": round(statistics.mean(primary_stt_latencies), 2),
            "post_corr_mean": round(statistics.mean(primary_corr_latencies), 2),
            "llm_mean": round(statistics.mean(llm_latencies), 2),
            "tts_mean": round(statistics.mean(tts_latencies), 2),
            "estimated_turn_mean": round(
                statistics.mean(primary_stt_latencies)
                + statistics.mean(primary_corr_latencies)
                + statistics.mean(llm_latencies)
                + statistics.mean(tts_latencies)
                + hybrid_warm_sec,
                2,
            ),
        },
        "rubric_evaluation": {
            "k_runs": rubric_k,
            "temperature": rubric_temp,
            "monotonic_separation": monotonic_ok,
            "tiers": rubric_by_tier,
        },
    }

    json_path = os.path.join(output_dir, "benchmark_report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    asr_rows_md = [
        f"| `{m}` | `{d['mean_wer_raw']*100:.1f}%` | `{d['mean_wer_corrected']*100:.1f}%` | "
        f"`{d['mean_kw_recall_raw']*100:.1f}%` -> **`{d['mean_kw_recall_corrected']*100:.1f}%`** | `{d['stt_mean_sec']}s` |"
        for m, d in asr_by_model.items()
    ]
    rag_rows_md = [
        f"| `{m}` | `{d['recall_at_k']*100:.1f}%` | `{d['mrr_at_k']:.3f}` | `{d['warm_query_ms']} ms` |"
        for m, d in rag_summary["modes"].items()
    ]
    tier_rows_md = [
        f"| `{t}` | `{d['overall_mean']}/10` | `{d['overall_std']}` | `{d['valid_json_rate']*100:.0f}%` |"
        for t, d in rubric_by_tier.items()
    ]

    md_lines = [
        "# Báo cáo Benchmark Định lượng (100% Local — CS311 UIT)",
        f"- **Thời điểm chạy:** `{summary['timestamp']}`",
        f"- **Nguồn audio:** {summary['note']}",
        "",
        "## 1. Chất lượng ASR (Code-Switching Việt–Anh + Tiếng Anh)",
        "| Model Whisper | WER Raw | WER + Post-Correction | IT Keyword Recall | STT Mean (s) |",
        "| :--- | :---: | :---: | :---: | :---: |",
        *asr_rows_md,
        "",
        f"## 2. Chất lượng & Độ trễ RAG 2.0 (Kho {rag_summary['question_bank_size']} câu, {rag_summary['eval_queries']} truy vấn, Top-5)",
        f"- **Thời gian nạp model embedding lần đầu (Cold Load):** `{rag_summary['cold_load_sec']}s`",
        "| Chế độ truy xuất | Recall@5 | MRR@5 | Warm Query Latency |",
        "| :--- | :---: | :---: | :---: |",
        *rag_rows_md,
        "",
        "## 3. Độ trễ từng khâu và tổng ước tính (không đo trực tiếp đầu cuối)",
        "| Khâu xử lý | Độ trễ trung bình |",
        "| :--- | :---: |",
        f"| RAG {rank_mode} (Warm query trên CPU) | `{summary['latency_sec']['rag_warm_query_ms']} ms` |",
        f"| STT (`{primary_model}`) | `{summary['latency_sec']['stt_mean']}s` |",
        f"| Context-Aware Post-Correction | `{summary['latency_sec']['post_corr_mean']}s` |",
        f"| Interviewer LLM (Ollama local) | `{summary['latency_sec']['llm_mean']}s` |",
        f"| TTS cấu hình {TTS_ENGINE} (có thể dự phòng Piper) | `{summary['latency_sec']['tts_mean']}s` |",
        f"| **Tổng ước tính gồm một truy vấn RAG** | **`{summary['latency_sec']['estimated_turn_mean']}s`** |",
        "",
        f"## 4. Đánh giá Rubric 3 mức ứng viên (K={rubric_k}, temperature={rubric_temp})",
        f"- **Phân tách đơn điệu (`Strong > Average > Weak`):** `{'THIẾU DỮ LIỆU' if monotonic_ok is None else ('ĐẠT' if monotonic_ok else 'CHƯA ĐẠT')}`",
        "| Mức ứng viên | Điểm TB | Độ lệch chuẩn (Std) | JSON hợp lệ |",
        "| :--- | :---: | :---: | :---: |",
        *tier_rows_md,
    ]
    md_path = os.path.join(output_dir, "benchmark_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=os.path.join(BASE_DIR, "benchmarks", "runs", datetime.now().strftime("%Y%m%d_%H%M%S")))
    parser.add_argument("--manifest", default=None, help="Đường dẫn manifest.json cho audio thu âm người thật")
    parser.add_argument("--asr-models", nargs="+", default=None, help="Danh sách model Whisper cần so sánh, vd: small large-v3-turbo")
    parser.add_argument("--rag-only", action="store_true", help="Chỉ chạy benchmark RAG 2.0 (không cần Ollama/Whisper)")
    parser.add_argument("--rubric-k", type=int, default=3, help="Số lần lặp chấm Rubric cho mỗi mức ứng viên")
    parser.add_argument("--rubric-temp", type=float, default=0.2, help="Temperature cho benchmark độ nhất quán Rubric")
    args = parser.parse_args()
    res = run_all_benchmarks(
        args.output_dir,
        manifest_path=args.manifest,
        asr_models=args.asr_models,
        rag_only=args.rag_only,
        rubric_k=args.rubric_k,
        rubric_temp=args.rubric_temp,
    )
    print(json.dumps(res.get("rag") if args.rag_only else res["latency_sec"], indent=2, ensure_ascii=False))
    print("Saved benchmark reports to:", args.output_dir)
