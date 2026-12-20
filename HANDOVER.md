# HANDOVER — Đồ án CS311 (UIT): Voice-Enabled Multi-Agent Technical Interviewer

> Tài liệu tóm tắt toàn bộ bối cảnh, chức năng đã làm, lộ trình tiếp theo và các lưu ý kỹ thuật quan trọng để tiếp tục phát triển dự án trên tài khoản / thiết bị khác.

---

## 1. Thông tin môn học & Ràng buộc bắt buộc
* **Môn học:** CS311 — Các kỹ thuật lập trình trong Trí tuệ nhân tạo (AI Engineering 2026, UIT).
* **Tài liệu gốc:** `/home/huy-impossible/Downloads/CS311` và file lịch báo cáo `/home/huy-impossible/Downloads/Đăng ký chủ đề  và lịch báo cáo.xlsx`.
* **Ngày báo cáo:** **29/12/2026** (làm cá nhân cho phần đề tài này).
* **Yêu cầu bắt buộc của giảng viên:**
  1. **KHÔNG gọi Cloud API bên thứ ba** (OpenAI, Gemini, Groq...) — hệ thống phải chạy **100% Local / Self-hosted**.
  2. **Sản phẩm nộp:** Cuốn báo cáo **PDF** (chiếm 50% điểm đồ án) + **Slide PPTX (15–20 slides)** + **Link GitHub** (có README, `requirements.txt` đầy đủ).
  3. **Thời lượng báo cáo + demo:** 15 phút.
* **Tên đề tài đề xuất:**
  * *Tiếng Anh:* Voice-Enabled Multi-Agent Technical Interviewer with Context-Aware Code-Switching STT & Speech Coaching
  * *Tiếng Việt:* Xây dựng hệ thống Đa tác nhân Phỏng vấn Kỹ thuật bằng Giọng nói tích hợp Khử lỗi STT Đa ngữ (Việt–Anh) và Đánh giá Kỹ năng Giao tiếp

---

## 2. Cấu hình máy & Stack 100% Local đang chạy
* **Phần cứng:** Laptop NVIDIA GeForce **RTX 3050 6GB VRAM**, **15GB RAM**, Ubuntu Linux.
* **Thư mục mã nguồn:** `/home/huy-impossible/cs311-voice-interviewer`
* **Stack 100% Local (Offline, Zero Cloud API):**
  * **UI & Audio I/O:** `Gradio` (`app.py`)
  * **ASR (STT):** `faster-whisper` model **`large-v3-turbo`** (`int8`, chạy trên **GPU RTX 3050**, tốn ~1.5GB VRAM, độ trễ thực tế **~0.93s**).
  * **LLM (Brain & Post-Correction):** **Ollama** local model **`qwen2.5:3b`** (tốn ~2.2GB VRAM, độ trễ thực tế **~0.9s**).
  * **TTS:** **Piper TTS** model tiếng Việt `models/piper/vi_VN-vais1000-medium.onnx` (chạy CPU offline, độ trễ **~0.7–0.9s**).
  * **Tổng VRAM tiêu thụ:** ~3.7GB / 6GB VRAM (chạy song song mượt mà).

---

## 3. Các chức năng ĐÃ HOÀN THIỆN (Giai đoạn 1–4 — Full Pipeline 100% Local)
1. **Giao diện phỏng vấn bằng giọng nói & dự phòng ([app.py](file:///home/ewik/Downloads/CS311/Interview-/app.py), [app_lan.py](file:///home/ewik/Downloads/CS311/Interview-/app_lan.py)):**
   * Ghi âm trực tiếp qua mic, upload file audio, nhập văn bản dự phòng hoặc chọn audio mẫu khi mic lỗi.
   * Hỗ trợ chạy qua mạng LAN bằng HTTPS tự ký (`app_lan.py`) để dùng micro từ điện thoại.
   * Chọn chế độ ngôn ngữ ASR, bật/tắt **Context-Aware ASR Post-Correction**, hiển thị `Speech Metrics` (thời lượng, WPM, Pause Ratio, từ đệm) và `Latency` từng khâu.
2. **Audio STT & Context-Aware Post-Correction ([src/audio/stt.py](file:///home/ewik/Downloads/CS311/Interview-/src/audio/stt.py), [src/audio/post_correction.py](file:///home/ewik/Downloads/CS311/Interview-/src/audio/post_correction.py)):**
   * `faster-whisper` (`large-v3-turbo`, `int8`, tự động fallback CPU nếu không có CUDA), tích hợp Silero VAD và đo `Pause Ratio`.
   * Post-Correction 2 tầng: chuẩn hóa phiên âm thuật ngữ IT theo ngữ cảnh + `qwen2.5:3b` few-shot có guard chống đổi đại từ, chèn prompt và hallucination.
3. **Offline TTS + Code-Switching G2P Normalization ([src/audio/tts.py](file:///home/ewik/Downloads/CS311/Interview-/src/audio/tts.py)):**
   * Piper TTS in-process cache trên CPU kèm bảng ánh xạ phiên âm thuật ngữ IT 1-pass regex.
4. **Data & RAG 2.0 ([data/question_bank.json](file:///home/ewik/Downloads/CS311/Interview-/data/question_bank.json), [src/rag/retriever.py](file:///home/ewik/Downloads/CS311/Interview-/src/rag/retriever.py), [src/rag/document_loader.py](file:///home/ewik/Downloads/CS311/Interview-/src/rag/document_loader.py)):**
   * Kho 80 câu hỏi kỹ thuật (7 chủ đề, 3 mức độ), upload PDF CV (`pypdf`) + JD.
   * Hybrid Search (`BM25` + `paraphrase-multilingual-MiniLM-L12-v2` CPU) + `RRF` + Lightweight Lexical Reranker, hỗ trợ 3 chế độ `bm25`/`dense`/`hybrid` và `warmup()`.
5. **Multi-Agent & Episodic Memory ([src/agents/](file:///home/ewik/Downloads/CS311/Interview-/src/agents/)):**
   * 3 Agent tách biệt: `CV-JD Analyzer Agent`, `Interviewer Agent` (Short-term + Episodic Memory ghi nhận `notes_strengths`/`notes_gaps`), `Evaluator & Speech Coach Agent` (JSON Rubric 4 tiêu chí).
6. **Kiểm thử & Benchmark ([tests/test_offline_suite.py](file:///home/ewik/Downloads/CS311/Interview-/tests/test_offline_suite.py), [benchmarks/run_benchmarks.py](file:///home/ewik/Downloads/CS311/Interview-/benchmarks/run_benchmarks.py)):**
   * Bộ unit tests offline và script benchmark đầy đủ: ASR (15 câu / hỗ trợ `--manifest` audio thật + so sánh nhiều model), RAG 2.0 (Recall@5, MRR@5, warm latency), End-to-End Latency và Rubric 3 mức ứng viên (Tốt / Trung bình / Yếu).

---

## 4. Việc còn lại (đến 28/12/2026)

| Hạng mục | Việc cần làm |
| :--- | :--- |
| **Thu âm thật & Chạy lại Full Benchmark** | Thu âm 15–20 câu thật (tạo `manifest.json`), chạy `python -m benchmarks.run_benchmarks --manifest ... --asr-models small large-v3-turbo` khi bật `ollama serve` để cập nhật số liệu mới vào `benchmarks/results/`. |
| **Đóng gói & Báo cáo cuối kỳ** | Hoàn thiện **cuốn báo cáo PDF (50% điểm)**, **15–20 slide PPTX**, quay **video backup demo 15 phút** và push GitHub. |

---

## 5. Những điều CỰC KỲ LƯU Ý (Tránh lặp lại lỗi đã fix)
1. **Tuyệt đối giữ `av<14` trong `requirements.txt`:** `av==19.x` gây lỗi `TypeError: open() got an unexpected keyword argument 'metadata_errors'` với `faster-whisper==1.2.1`. Hiện đã pin `av<14` (`av==13.1.0`).
2. **Thư viện CUDA cho `faster-whisper`:** Máy không cài sẵn `libcublas.so.12` ở cấp hệ thống, nên **phải giữ** `nvidia-cublas-cu12` và `nvidia-cudnn-cu12` trong `.venv` cùng hàm `_preload_venv_cuda_libs()` ở đầu `src/audio/stt.py`.
3. **Không dùng `python3 -m venv`:** Máy chưa cài `python3.12-venv`; đã cài sẵn **`uv`** tại `~/.local/bin/uv` — dùng `uv pip install ...` để cài thêm thư viện cực nhanh.
4. **Giới hạn 6GB VRAM:** Khi thêm embedding model cho RAG 2.0 (Giai đoạn 2), nên chạy **Sentence-Transformers trên CPU** (rất nhẹ, ~300MB RAM) để không làm tràn 6GB VRAM đang chia cho `whisper-large-v3-turbo` + `qwen2.5:3b`.
5. **Cách chạy lại app nhanh:**
   ```bash
   cd /home/huy-impossible/cs311-voice-interviewer
   source .venv/bin/activate
   python app.py
   ```
   *(Đảm bảo dịch vụ `ollama` đang chạy và đã có model `qwen2.5:3b`.)*
6. **Gợi ý prompt khi mở chat trên tài khoản mới:**
   > *"Hãy đọc file `/home/huy-impossible/cs311-voice-interviewer/HANDOVER.md` để nắm toàn bộ ngữ cảnh đồ án CS311 (100% Local, không gọi Cloud API), sau đó giúp tôi triển khai tiếp Giai đoạn 2 (Upload CV/JD + RAG 2.0)."*
