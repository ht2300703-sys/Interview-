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
from src.config import BASE_DIR
from src.rag.retriever import HybridQuestionRetriever

TEST_UTTERANCES = [
    {
        "id": "vi_en_01",
        "reference": "Em dùng RAG kết hợp BM25 và Vector Search để giảm hallucination cho LLM.",
        "it_terms": ["RAG", "BM25", "Vector", "hallucination", "LLM"],
        "context": "AI Engineer, RAG, BM25, Vector Search, hallucination, LLM",
    },
    {
        "id": "vi_en_02",
        "reference": "Hệ thống dùng FastAPI với Python và Docker để triển khai backend nhanh hơn.",
        "it_terms": ["FastAPI", "Python", "Docker", "backend"],
        "context": "Python, FastAPI, Docker, Backend",
    },
    {
        "id": "vi_en_03",
        "reference": "Em sử dụng Redis làm cache để tối ưu latency khi gọi API.",
        "it_terms": ["Redis", "cache", "latency", "API"],
        "context": "Redis, Cache, Latency, API",
    },
    {
        "id": "vi_en_04",
        "reference": "Để chạy LLM local trên GPU VRAM nhỏ em dùng Quantization với Ollama.",
        "it_terms": ["LLM", "GPU", "VRAM", "Quantization", "Ollama"],
        "context": "LLM, GPU, VRAM, Quantization, Ollama",
    },
    {
        "id": "vi_en_05",
        "reference": "Trong AI Agent em dùng Episodic Memory để ghi nhớ lịch sử phỏng vấn.",
        "it_terms": ["AI Agent", "Episodic Memory"],
        "context": "AI Agent, Episodic Memory, Context Engineering",
    },
]


def _ensure_synthetic_audio(audio_dir: str) -> list[dict]:
    os.makedirs(audio_dir, exist_ok=True)
    items = []
    for u in TEST_UTTERANCES:
        wav_out = os.path.join(audio_dir, f"{u['id']}.wav")
        if not os.path.exists(wav_out):
            tmp_wav, _ = text_to_speech(u["reference"])
            os.replace(tmp_wav, wav_out)
        items.append({**u, "wav_path": wav_out})
    return items


def run_all_benchmarks(output_dir: str) -> dict:
    os.makedirs(output_dir, exist_ok=True)
    audio_dir = os.path.join(BASE_DIR, "data", "test_audio")
    dataset = _ensure_synthetic_audio(audio_dir)

    # 1. ASR WER & IT Term Recall: large-v3-turbo (Raw) vs large-v3-turbo + Post-Correction
    unload_whisper_model()
    asr_rows = []
    stt_latencies, corr_latencies = [], []

    # Warm-up 1 lần để đo latency ổn định
    _ = transcribe_audio(dataset[0]["wav_path"], language="vi")

    for item in dataset:
        stt = transcribe_audio(item["wav_path"], language="vi", hotwords=item["context"].replace(",", " "))
        corr = correct_asr_text_detailed(stt.text, context_keywords=item["context"])
        stt_latencies.append(stt.latency_sec)
        corr_latencies.append(corr.latency_sec)

        asr_rows.append(
            {
                "id": item["id"],
                "reference": item["reference"],
                "raw_asr": stt.text,
                "corrected_asr": corr.text,
                "wer_raw": compute_wer(item["reference"], stt.text),
                "wer_corrected": compute_wer(item["reference"], corr.text),
                "kw_recall_raw": compute_keyword_recall(item["it_terms"], stt.text),
                "kw_recall_corrected": compute_keyword_recall(item["it_terms"], corr.text),
                "stt_latency": stt.latency_sec,
                "corr_latency": corr.latency_sec,
            }
        )

    # 2. RAG 2.0 + LLM + TTS Latency
    retriever = HybridQuestionRetriever()
    t_rag0 = time.perf_counter()
    qs = retriever.retrieve("AI Engineer RAG LLM Python Docker Redis", top_k=5)
    rag_latency = round(time.perf_counter() - t_rag0, 3)

    agent = InterviewerAgent("AI Engineer")
    agent.reset("AI Engineer", planned_questions=qs)
    llm_latencies, tts_latencies = [], []
    for item in dataset[:3]:
        reply, l_lat = agent.respond(item["reference"])
        _, t_lat = text_to_speech(reply)
        llm_latencies.append(l_lat)
        tts_latencies.append(t_lat)

    # 3. Rubric Scoring Consistency (K=3 runs, temperature=0.0)
    mem = InterviewMemory(role_topic="AI Engineer")
    mem.turns = [
        TurnRecord(
            question="RAG là gì và Hybrid Search hoạt động thế nào?",
            answer_raw=dataset[0]["reference"],
            answer_corrected=dataset[0]["reference"],
            wpm=132.0,
            filler_count=1,
            duration_sec=7.5,
            pause_ratio=0.14,
        ),
        TurnRecord(
            question="Bạn tối ưu latency và VRAM như thế nào?",
            answer_raw=dataset[2]["reference"] + " " + dataset[3]["reference"],
            answer_corrected=dataset[2]["reference"] + " " + dataset[3]["reference"],
            wpm=128.0,
            filler_count=0,
            duration_sec=11.0,
            pause_ratio=0.12,
        ),
    ]
    rubric_runs = []
    for _ in range(3):
        ev = evaluate_interview_structured(mem, temperature=0.0)
        rubric_runs.append(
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

    valid_rubric = [r for r in rubric_runs if not r["used_fallback"]]
    overall_scores = [r["overall"] for r in valid_rubric] or [0.0]

    summary = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "note": "Audio kiểm thử được tổng hợp 100% cục bộ bằng Piper TTS (Zero Cloud API).",
        "asr": {
            "mean_wer_raw": round(statistics.mean(r["wer_raw"] for r in asr_rows), 4),
            "mean_wer_corrected": round(statistics.mean(r["wer_corrected"] for r in asr_rows), 4),
            "mean_kw_recall_raw": round(statistics.mean(r["kw_recall_raw"] for r in asr_rows), 4),
            "mean_kw_recall_corrected": round(statistics.mean(r["kw_recall_corrected"] for r in asr_rows), 4),
            "rows": asr_rows,
        },
        "latency_sec": {
            "rag_hybrid_cpu": rag_latency,
            "stt_mean": round(statistics.mean(stt_latencies), 2),
            "post_corr_mean": round(statistics.mean(corr_latencies), 2),
            "llm_mean": round(statistics.mean(llm_latencies), 2),
            "tts_mean": round(statistics.mean(tts_latencies), 2),
            "e2e_turn_mean": round(
                statistics.mean(stt_latencies)
                + statistics.mean(corr_latencies)
                + statistics.mean(llm_latencies)
                + statistics.mean(tts_latencies),
                2,
            ),
        },
        "rubric_consistency": {
            "runs": rubric_runs,
            "valid_json_rate": round(len(valid_rubric) / len(rubric_runs), 2),
            "overall_mean": round(statistics.mean(overall_scores), 2),
            "overall_std": round(statistics.pstdev(overall_scores), 3),
            "overall_range": round(max(overall_scores) - min(overall_scores), 2),
        },
    }

    json_path = os.path.join(output_dir, "benchmark_report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    md_lines = [
        "# Báo cáo Benchmark Định lượng (100% Local — CS311 UIT)",
        f"- **Thời điểm chạy:** `{summary['timestamp']}`",
        f"- **Ghi chú:** {summary['note']}",
        "",
        "## 1. Chất lượng ASR (Code-Switching Việt–Anh)",
        f"- **WER trung bình (Raw `large-v3-turbo`):** `{summary['asr']['mean_wer_raw']*100:.1f}%`",
        f"- **WER trung bình (`large-v3-turbo` + Post-Correction):** `{summary['asr']['mean_wer_corrected']*100:.1f}%`",
        f"- **IT Keyword Recall (Raw -> Post-Corrected):** `{summary['asr']['mean_kw_recall_raw']*100:.1f}%` -> **`{summary['asr']['mean_kw_recall_corrected']*100:.1f}%`**",
        "",
        "## 2. Độ trễ từng khâu & End-to-End (100% Local trên RTX 3050 6GB)",
        "| Khâu xử lý | Độ trễ trung bình (s) |",
        "| :--- | :---: |",
        f"| RAG 2.0 (BM25 + Dense CPU + RRF) | `{summary['latency_sec']['rag_hybrid_cpu']}s` |",
        f"| STT (`faster-whisper large-v3-turbo` GPU) | `{summary['latency_sec']['stt_mean']}s` |",
        f"| Context-Aware Post-Correction (`qwen2.5:3b`) | `{summary['latency_sec']['post_corr_mean']}s` |",
        f"| Interviewer LLM (`qwen2.5:3b` Ollama) | `{summary['latency_sec']['llm_mean']}s` |",
        f"| Piper TTS (Offline CPU in-process) | `{summary['latency_sec']['tts_mean']}s` |",
        f"| **Tổng End-to-End 1 lượt phỏng vấn** | **`{summary['latency_sec']['e2e_turn_mean']}s`** |",
        "",
        "## 3. Độ nhất quán chấm điểm Rubric (K=3, temperature=0.0)",
        f"- **Tỷ lệ JSON hợp lệ:** `{summary['rubric_consistency']['valid_json_rate']*100:.0f}%`",
        f"- **Điểm tổng kết TB:** `{summary['rubric_consistency']['overall_mean']}/10` | **Độ lệch chuẩn (Std):** `{summary['rubric_consistency']['overall_std']}` | **Biên độ (Max-Min):** `{summary['rubric_consistency']['overall_range']}`",
    ]
    md_path = os.path.join(output_dir, "benchmark_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=os.path.join(BASE_DIR, "benchmarks", "results"))
    args = parser.parse_args()
    res = run_all_benchmarks(args.output_dir)
    print(json.dumps(res["latency_sec"], indent=2))
    print("Saved benchmark reports to:", args.output_dir)
