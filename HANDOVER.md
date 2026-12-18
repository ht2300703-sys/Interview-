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

## 3. Các chức năng ĐÃ HOÀN THIỆN (Giai đoạn 1 — MVP Audio 100% Local)
1. **Giao diện phỏng vấn bằng giọng nói ([app.py](file:///home/huy-impossible/cs311-voice-interviewer/app.py)):**
   * Ghi âm trực tiếp qua mic hoặc upload file audio.
   * Chọn chế độ ngôn ngữ ASR: `Tự động (Việt + Anh)`, `Tiếng Việt (pha thuật ngữ Anh)`, `Tiếng Anh (English)`.
   * Nút bật/tắt **Context-Aware ASR Post-Correction** và hiển thị song song `Raw ASR` vs `Post-Corrected ASR`.
   * Hiển thị **Speech Metrics** (thời lượng, tốc độ nói WPM, số từ đệm) và **Latency từng khâu** (STT + Post-Corr + LLM + TTS).
2. **Audio STT trên GPU ([src/audio/stt.py](file:///home/huy-impossible/cs311-voice-interviewer/src/audio/stt.py)):**
   * Tự động nạp `libcublas.so.12` và `libcudnn.so.9` từ `.venv` bằng `ctypes` (không cần cấu hình `LD_LIBRARY_PATH` thủ công).
   * Tích hợp Silero VAD (`vad_filter=True`), `beam_size=1`, `hotwords` kỹ thuật IT.
   * Đo **Speech Metrics cơ bản:** thời lượng, WPM, đếm từ đệm tiếng Việt (*"à", "ờm", "kiểu như", "thì là"...*).
3. **Context-Aware ASR Post-Correction ([src/audio/post_correction.py](file:///home/huy-impossible/cs311-voice-interviewer/src/audio/post_correction.py)):**
   * Dùng `qwen2.5:3b` (temperature `0.0`, ~0.6s) + ngữ cảnh vị trí phỏng vấn & câu hỏi gần nhất để sửa lỗi nhận dạng thuật ngữ IT bị Việt hóa (VD: *"LRE"* -> *"RAG"*, *"sự án"* -> *"dự án"*).
4. **Offline TTS + Code-Switching G2P Normalization ([src/audio/tts.py](file:///home/huy-impossible/cs311-voice-interviewer/src/audio/tts.py)):**
   * Dùng Piper TTS offline với `--length_scale 1.18`, `--sentence_silence 0.35`, `--noise_scale 0.5` để tránh đè chữ.
   * Có bảng ánh xạ phiên âm thuật ngữ IT (`IT_PRONUNCIATION_MAP`) 1-pass regex để đọc tự nhiên (`RAG` -> `rắc`, `AI Engineer` -> `ây ai en gi nia`, `Python` -> `pai thơn`...) thay vì đánh vần từng chữ cái.
5. **Interviewer Agent cơ bản ([src/agents/interviewer.py](file:///home/huy-impossible/cs311-voice-interviewer/src/agents/interviewer.py)):**
   * Gọi Ollama local (`http://localhost:11434/api/chat`), lưu lịch sử hội thoại, phản hồi ngắn gọn (3–5 câu, `num_predict=150`) tối ưu cho TTS.

---

## 4. Các chức năng CẦN LÀM TIẾP (Lộ trình đến 28/12/2026)

| Giai đoạn | Ngày mục tiêu | Việc cần làm |
| :--- | :--- | :--- |
| **Giai đoạn 2: Data & RAG 2.0** | 19–20/12 | Tạo bộ ~100 câu hỏi phỏng vấn chuẩn (1 mảng hẹp: *AI/ML* hoặc *Backend*). Thêm chức năng **Upload PDF CV & JD** (`pypdf`). Cài đặt **RAG 2.0** trong `src/rag/` (Hybrid Search: `rank_bm25` + `FAISS`/Sentence-Transformers local + Reranking) để chọn câu hỏi sát CV/JD và tự động trích từ khóa kỹ thuật nạp vào `hotwords` + `Post-Correction`. |
| **Giai đoạn 3: Multi-Agent & Memory** | 21–24/12 | Tách rõ **3 Agent**: (1) `CV-JD Analyzer Agent` tìm skill gaps; (2) `Voice Interviewer Agent` kết hợp **InterviewMemory** (nhớ ý đã trả lời tốt/chưa tốt để hỏi xoáy follow-up); (3) `Evaluator & Speech Coach Agent` chấm điểm theo **Rubric chuẩn** (Technical Accuracy, Depth, Problem Solving, Communication) và xuất báo cáo góp ý cuối buổi. Bổ sung đo **Pause Ratio** (tỷ lệ khoảng lặng) từ timestamps của Whisper. |
| **Giai đoạn 4: Evaluation (Cho báo cáo 50%)** | 25–26/12 | Thu âm 15–20 câu trả lời mẫu (Việt pha Anh + tiếng Anh) để đo định lượng: **(1) WER** của `base` vs `large-v3-turbo` vs `large-v3-turbo + Post-Correction`; **(2) End-to-End Latency**; **(3) Độ nhất quán chấm điểm Rubric**. |
| **Giai đoạn 5: Đóng gói & Báo cáo** | 27–28/12 | Push GitHub sạch đẹp (`README.md`, `requirements.txt`), viết **cuốn báo cáo PDF**, làm **15–20 slide PPTX**, quay video backup demo 15 phút. |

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
