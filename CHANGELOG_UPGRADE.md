> Tài liệu lịch sử của nhóm. Với bản bảo vệ mới, dùng README.md và CS311_Ban_giao.md. Không dùng thông số hay chỉ dẫn trong tài liệu cũ để kết luận trạng thái hiện tại.

# Tổng hợp thay đổi nâng cấp Interviewer, Evaluator, TTS và kho câu hỏi

Tài liệu ghi lại toàn bộ thay đổi trên nhánh `feat/ui-dark-studio` so với commit gốc `04cf994` (`main`), bao gồm nâng cấp Agent, phân cấp kinh nghiệm, cô lập ngành, TTS cục bộ, cấu hình và kết quả kiểm chứng.

## 1. Thay đổi theo từng file

| File | Thay đổi chính | Lý do thiết kế |
| :--- | :--- | :--- |
| `src/agents/interviewer.py` | Tách `guidance` sang `role: "system"`; khóa câu hỏi mới hoặc bật `adaptive_questioning`; thêm Dynamic RAG (`extract_tech_keywords`, `analysis.tech_keywords`); tái cấu trúc State Machine 5 pha (`warmup` → `deep_dive` → `behavioral` có kiểm tra đủ STAR qua `_check_star_sufficiency` → `motivation` → `wrap_up` dùng LLM giải đáp câu hỏi ngược của ứng viên và hẹn kết quả 3–5 ngày); tự phân nhánh hỏi dự án thực tế vs sấy kiến thức nền cho ứng viên mới; thêm `_FREEFORM_AXES` xoay 4 trục cho vị trí ngoài kho; thêm `detect_answer_red_flags()` lọc theo ngành; thêm `_is_closing_intent()` và cấm lặp cụm phiên âm lỗi. | Mô phỏng sát quy trình phỏng vấn thực tế 5 pha (cắt pha khi đủ thông tin, đào sâu 1 nấc khi thiếu STAR), tránh model 3B bịa ý từ `expected_points` và kẹt 1 chủ đề. |
| `src/agents/memory.py` | Thêm `LEVEL_PROFILES` (`intern_fresher`, `junior`, `middle`, `senior`), `normalize_candidate_level()`, `infer_candidate_level()`, `get_level_profile()`; thêm theo dõi điểm theo mảng (`topic_scorecard_summary`, `weakest_topic`, `candidate_tier`), cờ tiến trình pha (`behavioral_turns`, `behavioral_done`, `motivation_done`, `candidate_asked_question`) và `TurnRecord.turn_score` / `red_flag_count`. | Điều chỉnh độ khó câu hỏi, lưu tiến trình 5 pha và thang kỳ vọng chấm điểm theo đúng số năm kinh nghiệm. |
| `src/agents/evaluator.py` | Thêm nhánh `has_voice = total_dur > 0.0` (tách chế độ nhập text); tra `expected_points` theo `question_id`; tạo bảng `QuestionReview` bằng Python từ thuật ngữ dương tính và red flags; áp dụng Score Cap theo số lượng lỗi nghiêm trọng; bơm `lvl_profile['evaluator_instruction']` và tiến trình 5 pha vào prompt. | Tránh chấm khống Speech Metrics khi nhập text, giảm lỗi model 3B đọc sót ý hoặc nén điểm quá mức. |
| `src/agents/analyzer.py` | Bổ sung trích xuất `projects` từ CV (`_extract_cv_projects_fallback`); nâng cấp `generate_dynamic_questions()` hỗ trợ 4 provider (`bank`, `ollama`, `gemini` với `responseSchema`, `openai_compat` cho Groq/OpenRouter/OpenAI), lọc PII (`redact_pii_for_external_api`), phân bổ câu hỏi theo Dự án + JD + Cấp độ (`_build_question_blueprint`), cache SHA-256 tại `tmp_audio/planner_cache/`, validate Pydantic và tự fallback về RAG bank. | Sinh bộ câu hỏi sát dự án thật trong CV và JD (kể cả vị trí ngoài bank) chỉ với 1 lượt gọi API lúc tạo phiên, không gửi dữ liệu cá nhân ra ngoài. |
| `data/question_bank.json` | Bổ sung 45 câu hỏi mới (`eval_01..08`, `data_01..08`, `mlops_01..08`, `sys_01..08`, `devops_01..13`), nâng tổng kho từ 80 lên 125 câu thuộc 16 chủ đề (tách riêng 5 chủ đề con cho DevOps). | Phủ thêm `LLM & RAG Evaluation`, `Data & Vector DB`, `MLOps & Serving`, `AI System Design` và 5 mảng `DevOps/Cloud` từ Junior đến Senior. |
| `src/rag/retriever.py` | Thêm `get_role_allowed_topics()`, `is_role_in_bank()`, tham số `target_level` và `allowed_topics` trong `retrieve()`; mở rộng `KNOWN_TECH_TERMS` (thêm DevOps, Mobile/Flutter, Eval) và phân biệt `ReAct` vs `ReactJS`, `ASR` Speech vs Attack Success Rate. | Ngăn bốc câu hỏi lạc ngành (vd: DevOps/Mobile không bị hỏi RAG), ưu tiên độ khó khớp cấp độ ứng viên. |
| `src/audio/tts.py` | Tích hợp `VieNeu-TTS` (`_synthesize_vieneu`, mặc định `v3turbo` 48 kHz) và `edge-tts` (`_synthesize_edge_tts`, retry 1 lần), tự fallback về Piper (`length_scale=0.95`, `noise_scale=0.667`) nếu lỗi. | Thay thế giọng Piper đơn ngữ chậm và phát âm ngọng thuật ngữ IT bằng giọng tự nhiên chạy cục bộ. |
| `src/audio/post_correction.py` | Thêm quy tắc phiên âm DevOps và Mobile (`đếp ốp`, `đóc cơ phai`, `gít hắp ắc sần`, `phờ lát tơ`, `ét qui eo lai`, `két nét guốc i mây`, `uốc ma nê gơ`); tách ngữ cảnh `ri ắc` (`ReAct` vs `ReactJS`) và `in bốn` (`INT4` khi có ngữ cảnh quantization). | Giảm nhận nhầm phiên âm giữa các ngành Web/Mobile/DevOps và AI. |
| `src/config.py`, `.env.example`, `requirements.txt` | Thêm cấu hình `TTS_ENGINE=vieneu`, `VIENEU_MODE`, `VIENEU_VOICE`, `EDGE_TTS_*`, `ENABLE_ADAPTIVE_QUESTIONING=false`, `ENABLE_DYNAMIC_CV_PLANNER=false`, `DYNAMIC_CV_QUESTION_COUNT=6`, `PLANNER_PROVIDER=bank`, `GEMINI_API_KEY`, `GEMINI_MODEL`, `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_PLANNER_MODEL`, `INTERVIEW_MIN_TURNS=6`, `INTERVIEW_MAX_TURNS=10`, `INTERVIEW_EARLY_STOP_TURNS=4`; thêm `vieneu>=3.9.0`, `edge-tts>=7.0.0`. | Cho phép bật/tắt tính năng nặng, chuyển đổi giữa offline bank và External API Planner theo phần cứng. |
| `web_server.py`, `web/index.html`, `web/app.js` | Thêm dropdown **Cấp độ / Kinh nghiệm**; truyền `candidate_level`, `allowed_topics`, `is_role_in_bank`, `planner_provider`; cập nhật `greeting` nêu lộ trình 4 phần và nhắc dự án trong CV; hỗ trợ `.mp3` tại `/api/audio/{filename}`; hiển thị bảng `question_reviews` và nhãn chế độ nhập văn bản trên modal Rubric. | Đồng bộ giao diện Dark Studio và API FastAPI với State Machine 5 pha và Hybrid/External Planner. |
| `start_ollama.sh`, `test_asr_quick.py`, `README.md` | Tạo `start_ollama.sh` (`--bg` / foreground, tự `pull` model theo `.env`); tạo công cụ tạm `test_asr_quick.py` test nhanh ASR qua CLI/Web; cập nhật `README.md`. | Tiện khởi động backend Ollama và kiểm thử riêng pipeline ASR. |

## 2. Cấu hình biến môi trường mới

| Biến môi trường (`.env`) | Mặc định | Tác dụng |
| :--- | :---: | :--- |
| `TTS_ENGINE` | `vieneu` | Chọn engine đọc (`vieneu` cục bộ, `edge` online, `piper` offline nhẹ). |
| `VIENEU_MODE` | `v3turbo` | Chọn model VieNeu (`v3turbo` 48 kHz hoặc `v3nano` nhẹ hơn cho CPU yếu). |
| `ENABLE_ADAPTIVE_QUESTIONING` | `false` | Bật `true` để Interviewer viết lại câu hỏi bank neo vào dự án ứng viên. |
| `ENABLE_DYNAMIC_CV_PLANNER` | `false` | Bật `true` để LLM sinh thêm câu hỏi từ CV/JD lúc tạo phiên. |
| `PLANNER_PROVIDER` | `bank` | Chọn nguồn sinh câu hỏi (`bank` offline, `ollama`, `gemini`, `openai_compat`). |
| `GEMINI_API_KEY` / `OPENAI_API_KEY` | *(trống)* | Khóa API dùng khi bật `PLANNER_PROVIDER=gemini` hoặc `openai_compat` (tự fallback về `bank` nếu trống/lỗi). |
| `INTERVIEW_MIN_TURNS` / `MAX_TURNS` | `6` / `10` | Giới hạn số lượt trao đổi trước khi chuyển sang Wrap-up. |

## 3. Kiểm chứng đã chạy

- Unit test offline: `.venv/bin/python -m unittest discover -s tests -v` — 12/12 test pass.
- Kiểm tra kho câu hỏi và cô lập ngành: xác nhận 125 câu hỏi (`Junior: 29`, `Middle: 62`, `Senior: 34`); mô phỏng 6 lượt `DevOps` mức `intern_fresher` xoay đủ 5 chủ đề con DevOps không lọt sang AI/RAG; vị trí `Mobile Engineer` tự chuyển sang `Free-form LLM`.
- Kiểm tra phân biệt thuật ngữ đa ngành: `ReactJS` vs `ReAct`, `INT4` vs `"in bốn"`, `ASR` Speech vs Security, và chuẩn hóa phiên âm Flutter/SQLite/WorkManager đều khớp đúng.
- Kiểm tra VieNeu-TTS v3turbo trên CPU: xuất WAV 48 kHz (`cold=41.48s`, `warm=8.59s` cho đoạn 5.12s); kiểm tra `start_ollama.sh --help` đọc đúng model từ `.env`.
- Kiểm tra State Machine 5 pha và External API Planner: mô phỏng đủ 5 pha (`warmup` → `deep_dive` → `behavioral` kiểm tra STAR → `motivation` → `wrap_up` giải đáp câu hỏi ngược → `completed`); kiểm tra mock `gemini` (`responseSchema`), `openai_compat`, ẩn danh PII, cache SHA-256 và fallback an toàn khi thiếu key.

## 4. Hạn chế

- Trên CPU với `qwen2.5:3b`, thời gian chấm Rubric vẫn cao (~70–89 giây cho phiên 6–7 lượt) và `VieNeu-TTS v3turbo` mất ~8–9 giây mỗi lượt; cần GPU và `qwen2.5:7b` khi triển khai trình bày.
- Nhánh nhập văn bản `/api/session/{session_id}/text` trong `web_server.py` không chạy `Post-Correction`, nên cụm phiên âm lạ ngoài bảng `_PHONETIC_IT_RULES` vẫn có thể đi thẳng vào transcript.
- Trạng thái phiên `_sessions` trong `web_server.py` lưu trong RAM của 1 tiến trình `uvicorn`, mất dữ liệu khi khởi động lại.
- Chưa đo kiểm lại toàn bộ luồng thu âm thực tế (STT + VieNeu-TTS) end-to-end sau các chỉnh sửa gần nhất.
