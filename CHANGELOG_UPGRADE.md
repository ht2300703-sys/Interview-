# Tổng hợp thay đổi nâng cấp Interviewer, Evaluator, RAG và giao diện web

Tài liệu ghi lại toàn bộ thay đổi trên nhánh `feat/ui-dark-studio` so với commit gốc `04cf994` (`main`), kèm cấu hình bật/tắt tính năng, kết quả kiểm chứng và các hạn chế còn lại.

## 1. Thay đổi theo từng file

| File | Thay đổi chính | Lý do thiết kế |
| :--- | :--- | :--- |
| `src/agents/interviewer.py` | Tách `guidance` khỏi tin nhắn `user` sang `role: "system"` trong `_build_request_messages()`; không truyền `next_q.expected_points` khi chuyển câu; truyền `answered_q.expected_points` làm mốc phản biện câu vừa trả lời; rút lịch sử gửi LLM xuống 3 cặp gần nhất (`[-6:]`); tăng `num_predict` lên `240`; thêm `_is_closing_intent()` trả lời kết thúc trực tiếp bằng Python; thêm Dynamic RAG (`_select_next_question` dùng `extract_tech_keywords`, `analysis.tech_keywords` và BM25); thêm cờ `adaptive_questioning` và `__deepcopy__`. | Ngăn `qwen2.5:3b` nhầm đáp án RAG là lời ứng viên, bỏ lỗi nhồi 2 câu hỏi/lượt và lặp chủ đề, tăng độ sâu phản biện và chốt kết thúc ổn định kể cả với câu trả lời dài. |
| `src/agents/evaluator.py` | Thêm nhánh `has_voice = total_dur > 0.0` để tách chế độ nhập văn bản khỏi Speech Metrics; tra `expected_points` theo `question_id` (`_get_expected_points_map`) đưa vào từng lượt transcript; bỏ `notes_gaps` khớp chuỗi thô khỏi prompt; thêm `QuestionReview` (`question_reviews` trong JSON và bảng phân tích theo từng lượt trong Markdown); siết `EVALUATOR_JSON_SYSTEM` (thang neo điểm, không trừ điểm lỗi của Interviewer, cấm nhận xét chung chung); tăng `num_predict` lên `900`. | Chấm điểm dựa trên đối chiếu tiêu chí từng câu, tránh chấm khống giọng nói khi nhập text và giảm nhận xét chung chung. |
| `src/agents/analyzer.py` | Thêm `generate_dynamic_questions()` sinh 1–5 `QuestionItem` động từ CV/JD và `skill_gaps` (mặc định tắt qua `ENABLE_DYNAMIC_CV_PLANNER`). | Bổ sung câu hỏi bám dự án thật trong CV khi triển khai trên máy có GPU/model mạnh hơn. |
| `data/question_bank.json` | Bổ sung 32 câu hỏi mới (`eval_01..08`, `data_01..08`, `mlops_01..08`, `sys_01..08`), nâng tổng kho từ 80 lên 112 câu (11 chủ đề). | Bổ sung 4 mảng thực tế: `LLM & RAG Evaluation`, `Data & Vector DB`, `MLOps & Serving`, `AI System Design`. |
| `src/rag/retriever.py` | Mở rộng danh sách `KNOWN_TECH_TERMS` với các thuật ngữ mới (`Kafka`, `Celery`, `Ray`, `RAGAS`, `DeepEval`, `pgvector`, `Qdrant`, `Milvus`, `HNSW`, `Circuit Breaker`, `Semantic Cache`, `ReAct`, `Guardrails`, `PII`, `TTFT`, `Observability`). | Giảm bỏ sót thuật ngữ kỹ thuật khi Dynamic RAG trích từ khóa từ câu trả lời. |
| `src/config.py`, `.env.example` | Thêm cờ cấu hình `ENABLE_ADAPTIVE_QUESTIONING=false`, `ENABLE_DYNAMIC_CV_PLANNER=false`, `DYNAMIC_CV_QUESTION_COUNT=3`. | Cho phép bật/tắt tính năng tốn tài nguyên tùy môi trường CPU hay GPU. |
| `web_server.py`, `web/app.js` | Gắn `retriever` và `adaptive_questioning` vào `InterviewerAgent`; gọi `generate_dynamic_questions()` tại `/api/session/start`; trả thêm `features` ở `/api/config` và `question_reviews` ở `/api/session/{session_id}/evaluate`; hiển thị bảng phân tích từng lượt và nhãn chế độ nhập văn bản trên giao diện Rubric. | Đồng bộ API FastAPI và giao diện Dark Studio với các nâng cấp backend. |
| `test_asr_quick.py` | Tạo công cụ tạm độc lập kiểm thử `STT` + `Post-Correction` cho file/thư mục âm thanh bất kỳ qua CLI hoặc Web UI kéo-thả (`--web`). | Kiểm thử riêng pipeline ASR không cần chạy Interviewer và TTS. |
| `README.md` | Cập nhật tiêu đề, bảng thành phần, lý do thiết kế, hướng dẫn chạy `web_server.py`/`test_asr_quick.py` và mục Hạn chế. | Đồng bộ tài liệu theo mã nguồn mới. |

## 2. Cấu hình bật/tắt tính năng nâng cao

| Biến môi trường (`.env`) | Mặc định | Tác dụng |
| :--- | :---: | :--- |
| `ENABLE_ADAPTIVE_QUESTIONING` | `false` | Khi đặt `true`, Interviewer viết lại câu hỏi từ bank thành câu hỏi tình huống gắn với dự án ứng viên vừa kể nhưng vẫn giữ từ khóa cốt lõi. |
| `ENABLE_DYNAMIC_CV_PLANNER` | `false` | Khi đặt `true` và có CV/JD, `/api/session/start` gọi LLM sinh thêm câu hỏi động trộn vào `planned_questions`. |
| `DYNAMIC_CV_QUESTION_COUNT` | `3` | Số câu hỏi động sinh thêm (giới hạn 1–5) khi bật `ENABLE_DYNAMIC_CV_PLANNER`. |

## 3. Kiểm chứng đã chạy

- Unit test offline: `.venv/bin/python -m unittest discover -s tests -v` — 12/12 test pass.
- Kiểm tra kho câu hỏi và Dynamic RAG: xác nhận 112 câu hỏi có `id` duy nhất thuộc 11 chủ đề; `extract_tech_keywords()` nhận đúng `Kafka`, `RAGAS`, `pgvector`, `DeepEval`, `Circuit Breaker`.
- Kiểm tra cờ bật/tắt: xác nhận `adaptive_questioning=True` tạo prompt neo câu hỏi theo dự án, `generate_dynamic_questions(..., enabled=False)` trả `[]`, và khi bật (`enabled=True`) parse đúng `QuestionItem` (`dyn_01`).
- Kiểm tra chốt kết thúc và báo cáo text-only: `_is_closing_intent()` trả lời kết thúc trực tiếp không gọi LLM; `format_evaluation_markdown()` hiển thị nhãn chế độ nhập văn bản và bảng `question_reviews`.

## 4. Hạn chế

- Thời gian chấm Rubric trên CPU với `qwen2.5:3b` còn cao (70–82 giây cho phiên 6–7 lượt do `num_predict=900` trong `src/agents/evaluator.py`); cần chuyển sang GPU và `qwen2.5:7b` khi triển khai trình bày.
- Endpoint `/api/session/{session_id}/text` trong `web_server.py` không chạy `Post-Correction`, nên nếu người dùng tự gõ phiên âm ASR nhiễu nặng, `qwen2.5:3b` vẫn có thể hiểu nhầm là sai thuật ngữ.
- Trạng thái phiên `_sessions` trong `web_server.py` lưu trong RAM của 1 tiến trình `uvicorn`, mất dữ liệu khi khởi động lại.
- Chưa đo kiểm lại toàn bộ luồng thu âm thực tế sau các thay đổi trên; `src/audio/stt.py` vẫn đang gom `ValueError` khi cấu hình sai `WHISPER_MODEL` thành trạng thái `silent`.
