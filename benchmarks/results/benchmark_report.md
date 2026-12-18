# Báo cáo Benchmark Định lượng (100% Local — CS311 UIT)
- **Thời điểm chạy:** `2026-12-18T03:13:14`
- **Ghi chú:** Audio kiểm thử được tổng hợp 100% cục bộ bằng Piper TTS (Zero Cloud API).

## 1. Chất lượng ASR (Code-Switching Việt–Anh)
- **WER trung bình (Raw `large-v3-turbo`):** `12.1%`
- **WER trung bình (`large-v3-turbo` + Post-Correction):** `34.5%`
- **IT Keyword Recall (Raw -> Post-Corrected):** `73.0%` -> **`87.0%`**

## 2. Độ trễ từng khâu & End-to-End (100% Local trên RTX 3050 6GB)
| Khâu xử lý | Độ trễ trung bình (s) |
| :--- | :---: |
| RAG 2.0 (BM25 + Dense CPU + RRF) | `3.575s` |
| STT (`faster-whisper large-v3-turbo` GPU) | `0.54s` |
| Context-Aware Post-Correction (`qwen2.5:3b`) | `0.77s` |
| Interviewer LLM (`qwen2.5:3b` Ollama) | `1.35s` |
| Piper TTS (Offline CPU in-process) | `0.36s` |
| **Tổng End-to-End 1 lượt phỏng vấn** | **`3.02s`** |

## 3. Độ nhất quán chấm điểm Rubric (K=3, temperature=0.0)
- **Tỷ lệ JSON hợp lệ:** `100%`
- **Điểm tổng kết TB:** `7.5/10` | **Độ lệch chuẩn (Std):** `0.0` | **Biên độ (Max-Min):** `0.0`
