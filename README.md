# Hệ thống phỏng vấn kỹ thuật từ CV và giọng nói, xuất điểm Rubric

Hệ thống chạy cục bộ bằng Ollama, `faster-whisper`, RAG 80 câu hỏi và Piper TTS. Đầu vào gồm CV dạng PDF, mô tả vị trí và câu trả lời bằng giọng nói hoặc văn bản; đầu ra gồm câu hỏi phản biện theo từng lượt, âm thanh phản hồi và báo cáo Rubric 4 tiêu chí.

## Thành phần hệ thống

| Thành phần | Làm gì | File |
| :--- | :--- | :--- |
| STT | Nhận file âm thanh, chạy `faster-whisper` (`int8`, Silero VAD) để xuất văn bản và chỉ số nói (`wpm`, `pause_ratio`, `filler_count`). | `src/audio/stt.py` |
| ASR Post-Correction | Nhận văn bản ASR thô và từ khóa ngữ cảnh, chuẩn hóa phiên âm thuật ngữ IT qua regex rồi lọc lại bằng LLM kèm guard chống đổi đại từ và hallucination. | `src/audio/post_correction.py` |
| RAG | Lập chỉ mục 80 câu hỏi (7 chủ đề) trong `data/question_bank.json`; truy xuất bằng BM25 kết hợp `paraphrase-multilingual-MiniLM-L12-v2` trên CPU, trộn kết quả qua RRF và rerank theo từ khóa. | `src/rag/retriever.py` |
| CV-JD Analyzer | Đọc PDF CV (`src/rag/document_loader.py`) và JD để rút trích `skills_matched`, `skill_gaps`, `tech_keywords` và `search_query`. | `src/agents/analyzer.py` |
| Interviewer | Giữ cửa sổ 3 cặp hội thoại gần nhất (`[-6:]`), phản biện dựa trên `expected_points` của câu vừa trả lời, chọn câu mới bằng Dynamic RAG (`extract_tech_keywords` + BM25) và trả lời kết thúc trực tiếp khi gặp `_CLOSING_PHRASES`. | `src/agents/interviewer.py` |
| Evaluator | Đối chiếu transcript với `expected_points` theo `question_id` để xuất JSON gồm 4 tiêu chí Rubric, bảng phân tích từng lượt (`question_reviews`), điểm mạnh, lỗ hổng và khuyến nghị; tách nhánh văn bản khi `total_duration_sec == 0`. | `src/agents/evaluator.py` |
| TTS | Chuyển thuật ngữ IT sang phiên âm G2P tiếng Việt rồi tổng hợp file WAV bằng Piper (`vi_VN-vais1000-medium.onnx`) trên CPU. | `src/audio/tts.py` |
| Web Server (FastAPI) | Cung cấp REST API quản lý phiên phỏng vấn và phục vụ giao diện web trong thư mục `web/`. | `web_server.py` |
| Gradio UI | Giao diện thay thế chạy cục bộ hoặc qua LAN HTTPS tự ký để cấp quyền micro trên điện thoại. | `app.py`, `app_lan.py` |
| ASR Quick Tester (tạm) | Kiểm thử độc lập `STT` và `Post-Correction` từ file hoặc thư mục âm thanh bất kỳ qua CLI hoặc trang web kéo-thả. | `test_asr_quick.py` |

## Lý do thiết kế chính

- Tách `guidance` khỏi tin nhắn `user` sang `role: "system"` trong `InterviewerAgent._build_request_messages()` (`src/agents/interviewer.py`) để `qwen2.5:3b` không nhầm `expected_points` với lời ứng viên.
- Không truyền `next_q.expected_points` lúc chuyển câu mới; chỉ truyền `answered_q.expected_points` làm mốc phản biện cho câu vừa trả lời để tránh lộ đáp án.
- Rút ngắn lịch sử gửi vào LLM xuống 3 cặp gần nhất (`[-6:]`) nhằm giảm lặp mẫu câu trên model 3B, đồng thời chốt dừng buổi phỏng vấn bằng Python trong `_is_closing_intent()` để không bị sót ở câu trả lời dài.
- Tra `expected_points` theo `question_id` trong `evaluate_interview_structured()` (`src/agents/evaluator.py`) và bỏ `notes_gaps` khớp chuỗi thô khỏi prompt nhằm giảm chấm oan khi đầu vào có nhiễu phiên âm.

## Cài đặt và chạy ứng dụng

### Bước 1: Cài Ollama và tải model LLM
```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama serve
ollama pull qwen2.5:3b
```
Khi triển khai trên máy có GPU 6–8 GB VRAM, đổi `OLLAMA_MODEL=qwen2.5:7b` trong `.env` để giảm lỗi đọc sót ý ở `Evaluator` và giảm độ trễ phản hồi.

### Bước 2: Cài môi trường Python (khuyên dùng Python 3.12)
```bash
cp .env.example .env
```
Kiểm tra cấu hình trong `.env`:
- `WHISPER_MODEL` nhận một trong các giá trị: `tiny`, `base`, `small`, `medium`, `large-v3-turbo`.
- Máy không có GPU NVIDIA đặt `WHISPER_DEVICE=cpu` và `WHISPER_COMPUTE_TYPE=int8`.

Cài gói cho máy có GPU NVIDIA (CUDA):
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Cài gói cho máy chỉ dùng CPU:
```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install $(grep -vE '^(nvidia-|#|$)' requirements.txt)
```

### Bước 3: Tải model giọng tiếng Việt cho Piper TTS
```bash
mkdir -p models/piper
wget -O models/piper/vi_VN-vais1000-medium.onnx \
  https://huggingface.co/rhasspy/piper-voices/resolve/main/vi/vi_VN/vais1000/medium/vi_VN-vais1000-medium.onnx
wget -O models/piper/vi_VN-vais1000-medium.onnx.json \
  https://huggingface.co/rhasspy/piper-voices/resolve/main/vi/vi_VN/vais1000/medium/vi_VN-vais1000-medium.onnx.json
```

### Bước 4: Khởi chạy
Chạy giao diện FastAPI (`web_server.py`, mặc định cổng `8000`):
```bash
.venv/bin/python web_server.py --port 8001
# Mở mạng LAN với HTTPS tự ký cho điện thoại:
.venv/bin/python web_server.py --lan --port 8001
```

Hoặc chạy giao diện Gradio:
```bash
.venv/bin/python app.py
# Qua mạng LAN HTTPS tự ký:
.venv/bin/python app_lan.py
```

Kiểm thử riêng pipeline ASR trên file âm thanh bất kỳ (công cụ tạm `test_asr_quick.py`):
```bash
# Chạy CLI trên file hoặc thư mục
.venv/bin/python test_asr_quick.py data/test_audio/vi_en_01.wav --model small

# Chạy giao diện kéo-thả tại http://127.0.0.1:8002
.venv/bin/python test_asr_quick.py --web --port 8002 --model small
```

## Kiểm thử và benchmark

```bash
# 12 unit test offline trong tests/test_offline_suite.py (không cần Ollama/GPU)
.venv/bin/python -m unittest discover -s tests -v

# Benchmark RAG (BM25 vs Dense vs Hybrid)
.venv/bin/python -m benchmarks.run_benchmarks --rag-only

# Benchmark đầy đủ (ASR + RAG + Latency + Rubric)
.venv/bin/python -m benchmarks.run_benchmarks --asr-models small large-v3-turbo
.venv/bin/python -m benchmarks.run_benchmarks --manifest data/real_audio/manifest.json
```

## Hạn chế

- Độ trễ chấm điểm cao trên CPU: thực nghiệm trên `qwen2.5:3b` chạy CPU mất 70–82 giây để chấm Rubric cho phiên 6–7 lượt (`num_predict=900` trong `src/agents/evaluator.py`).
- Nhánh nhập văn bản `/api/session/{session_id}/text` trong `web_server.py` không chạy `Post-Correction`, nên `qwen2.5:3b` có thể chấm nhầm là sai thuật ngữ nếu người dùng cố tình nhập phiên âm ASR nhiễu nặng.
- Trạng thái phiên `_sessions` trong `web_server.py` lưu trong RAM của một tiến trình `uvicorn`, mất toàn bộ dữ liệu phiên khi khởi động lại và chỉ phù hợp cho 1–3 phiên thử nghiệm đồng thời.
- Chưa đo kiểm lại toàn bộ luồng thu âm thực tế sau khi cập nhật `Interviewer` và `Evaluator`; ngoài ra khối `except ValueError` trong `src/audio/stt.py` đang gom lỗi sai tên `WHISPER_MODEL` thành trạng thái `silent`.
