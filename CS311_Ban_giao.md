# CS311 · Bản sửa phục vụ bảo vệ

**24/12/2026 · Nguồn gốc Interview--main.zip · Mã tham chiếu 97f369a**  
Dùng thư mục Interview-CS311 trong ZIP mới. Đây là bản sao đã chỉnh sửa. Mã 97f369a chỉ định danh bản gốc. Chưa có commit hay thao tác đẩy GitHub.

## 1. Việc cần làm trước khi trình bày

1. Mở bản mới trong thư mục riêng. Nếu nhóm đã có môi trường hoạt động, dùng lại Python của môi trường đó. Giữ bản chạy cũ để dự phòng. Đọc README trong ZIP nếu cần cài từ đầu.
2. Dùng `.env.example` làm cấu hình tham khảo. Đường dẫn đến tệp giọng Piper phải đúng với máy demo, gồm cả `.onnx` và `.onnx.json`. Có thể trỏ đến vị trí cũ bằng đường dẫn tuyệt đối. Nếu máy đã chuẩn bị VieNeu, dùng `TTS_ENGINE=vieneu` và môi trường đã cài thư viện tương ứng. Không cần chép khóa API.
3. Dùng `ollama list` để xác nhận model khớp `OLLAMA_MODEL`. Khởi động Ollama nếu chưa chạy. Chạy ba lệnh sau trong thư mục mới, với môi trường Python đã kích hoạt.

```text
python check_demo.py --voice
python -B -m unittest discover -s tests -v
python web_server.py --port 8001
```

4. Mở `http://127.0.0.1:8001`. Chạy thử một phiên trọn vẹn khi ngắt Internet. Xem lại ảnh đầu ra trước khi dùng làm bằng chứng. Chuẩn bị video dự phòng từ chính bản này.

**Giới hạn tại máy kiểm tra.** Kiểm tra cơ bản đọc được kho 125 câu. Ollama chưa báo model sẵn sàng và chưa có cặp tệp Piper tại đường dẫn mặc định. Chưa thử giọng thật, chưa xác minh Whisper, chưa có kết quả chấm từ LLM thật và chưa xác nhận chạy hoàn toàn ngoại tuyến trên máy trình bày. Gói ZIP không mang theo môi trường Python hay trọng số. Lệnh `--voice` giúp phát hiện lỗi TTS/Whisper trên máy đã chuẩn bị model, không sử dụng mic. Nếu TTS lỗi, lệnh thử đọc WAV có sẵn và vẫn báo lỗi TTS.

## 2. Chọn cách demo ít rủi ro

| Thời gian | Thao tác | Điểm cần chứng minh |
|---|---|---|
| 0–30 giây | Chọn AI Engineer, Intern / Fresher. Dùng TXT trong data/samples, dán JD mẫu đã rà soát. Giữ chế độ rảnh tay tắt, hiệu đính bật | Chỉ một từ khóa từ CV và câu hỏi liên quan |
| 30–80 giây | Bấm mic, trả lời rồi bấm dừng. Có thể nói về dự án tìm tài liệu bằng RAG, BM25 và Python nếu khớp câu hỏi | Xác nhận có thời lượng nói, bản nhận dạng và trạng thái hiệu đính. Không cần tạo lỗi giả |
| 80–120 giây | Trả lời thêm một câu kỹ thuật, nhấn Chấm điểm Rubric | Giải thích cách giữ mã câu cũ trong khi chọn câu mới. Có thể chấm phiên ngắn |
| 120–165 giây | Đối chiếu một trích đoạn trong bảng đánh giá với nội dung đã nói | Nêu rõ trích đoạn lấy từ bản chuẩn hóa. Nếu có cảnh báo dự phòng, không giới thiệu đó là điểm từ LLM |
| 165–180 giây | Chốt giới hạn và hướng cải thiện | Bộ quy tắc chưa hiểu mọi ngữ cảnh. Kết quả giúp ôn tập, chưa thay đánh giá của người phỏng vấn |

**Khi gặp lỗi.** Nếu mic không hoạt động, tải WAV đã chuẩn bị. Nếu thiếu Whisper, nhập chữ và nói rõ đang demo nhánh văn bản. Nếu thiếu TTS, vẫn có thể xem phản hồi chữ. Nếu Ollama không phản hồi ở bước hỏi kỹ thuật, cả nhánh chữ cũng có thể dừng. Khi đó chuyển sang video đã ghi trước và thông báo đây là lần chạy trước. Tránh dùng âm thanh chưa xác nhận quyền chia sẻ.

## 3. Những thay đổi cần đồng bộ vào báo cáo

| Nội dung | Phiên bản mới | Nơi kiểm tra |
|---|---|---|
| Đường vào micro | MediaRecorder gửi tệp tới /voice ở cả hai chế độ. Tự ngắt sau khoảng 1,6 giây im lặng khi rảnh tay và Web Audio hoạt động. Không còn nhận dạng trực tiếp từng từ bằng browser | web/app.js, tests/web_mic.cjs |
| Cấu hình demo | Chỉ chấp nhận Ollama trên máy cục bộ. Planner dùng bank hoặc Ollama. Loại bỏ các đường gọi Gemini, OpenAI-compatible và Edge TTS trong bản này. Whisper, Dense tìm model đã tải sẵn | src/config.py, src/agents/analyzer.py, src/audio/tts.py, src/audio/stt.py, src/rag/retriever.py |
| Đánh giá | Kiểm tra đủ bốn điểm hữu hạn trong khoảng 0–10 và nhận xét có nội dung. Dữ liệu sai chuyển sang ước lượng có cảnh báo. Giảm gắn cờ sai cho một nhóm câu phủ định về API key | src/agents/evaluator.py, src/agents/interviewer.py |
| Giải thích | Bảng nhận xét kèm tối đa 200 ký tự đầu của câu trả lời đã chuẩn hóa. Đây là trích đoạn để đối chiếu, chưa định vị từng cụm làm phát sinh điểm | src/agents/evaluator.py, web/app.js |
| Phiên hỗn hợp | WPM và khoảng lặng lấy trung bình trên các lượt nói. Phiên có audio giữ bốn trọng số 25%. Phiên toàn chữ dùng 30%, 30%, 30%, 10% | src/agents/evaluator.py, src/agents/memory.py |
| Điều phối | Câu tự do ngoài kho không tự đóng phiên chỉ vì thiếu ID. Web chặn gửi thêm khi hoàn tất, vẫn cho chấm điểm. Reset hủy phiên và bỏ bản thu đang dở. API không trả expected_points trong kế hoạch | web_server.py, web/app.js, src/agents/interviewer.py |
| Dữ liệu | Đã bỏ tên và liên hệ khỏi đầu CV mẫu. Phiên vẫn ở RAM, có tệp tạm trên đĩa. Reset không bảo đảm xóa mọi tệp. Chỉ dùng hồ sơ giả | data/samples, web_server.py |
| Đo lường | Tách kết quả mới khỏi dữ liệu cũ, ghi rõ khi thiếu Dense, sửa nhãn tổng độ trễ ước tính. Giữ nguyên kho và nhãn truy vấn | benchmarks/run_benchmarks.py, benchmarks/results/demo_125/ |

## 4. Số liệu có thể dùng

**Kiểm thử ngày 24/12.** 22/22 ca Python đạt, gồm 14 ca gốc và 8 ca bổ sung. Năm tổ hợp JavaScript đều chuyển âm thanh tới /voice và giữ đúng cờ hiệu đính. TestClient chạy các endpoint trong tiến trình. Bộ thử sử dụng phản hồi mô phỏng cho nhiều thành phần AI, DOM, micro và phát âm. Các kết quả này không đo độ chính xác nhận dạng hoặc năng lực chấm của mô hình. Log kiểm tra tài nguyên và log test nằm chung trong `benchmarks/results/demo_125/tests.txt`. Trạng thái preflight khác với kết quả unittest.

**Truy xuất thật.** Đã chạy trên 125 câu với 15 truy vấn, top 5, 34 ID có nhãn thuộc 7/16 chủ đề. Truy vấn không áp lọc vai trò hay cấp độ. Dùng cấu hình không có Dense.

| Phương pháp | Recall@5 | MRR@5 | Trung bình truy vấn trong lần chạy |
|---|---:|---:|---:|
| BM25 | 0,9833 | 0,9667 | 0,44 ms |
| BM25 qua RRF một danh sách và xếp lại theo từ khóa | 0,9833 | 0,9667 | 0,44 ms |

Thời gian ghi đến hai chữ số thập phân trên máy kiểm thử, không dùng làm cam kết độ trễ khi trình diễn. Hai phương pháp bằng nhau về hai chỉ số tổng hợp. Chưa đo Dense hoặc Hybrid đầy đủ trên kho mới. Bảng 80 câu ngày 20/12 và ASR năm mẫu ngày 18/12 chỉ là dữ liệu lịch sử. Không gộp hai phiên bản vào cùng kết luận.

### Đoạn có thể đưa vào chương kiểm thử

Phiên bản khảo sát có 125 câu hỏi, thuộc 16 chủ đề. Thực nghiệm truy xuất sử dụng 15 truy vấn với 34 mã câu hỏi liên quan phân biệt. BM25 và phương án xếp hạng lại dựa trên từ khóa cùng đạt Recall@5 bằng 0,9833 và MRR@5 bằng 0,9667. Do môi trường thử nghiệm chưa nạp mô hình nhúng, kết quả chỉ phản ánh hai phương án dựa trên từ vựng. Nhãn liên quan hiện bao phủ 7 trong 16 chủ đề. Cần bổ sung truy vấn cho những chủ đề còn thiếu và đánh giá Dense trên cùng tập dữ liệu trước khi kết luận về lợi ích của truy xuất kết hợp.

## 5. Ưu tiên còn lại

- Chạy phiên thật trước khi chỉnh hình thức. Ghi lại cấu hình, hai lượt có tiếng, cờ dự phòng, thời gian chấm và ảnh bảng điểm.
- Dùng bản hướng dẫn này để cập nhật các mục E05–E10, E12–E21 trong hồ sơ v1.0. Các số dòng của bản gốc có thể thay đổi. Ba mục trình bày cần rà soát trước tiên là đường micro, cách chấm và bảng benchmark.
- Giữ phạm vi ổn định cho đến sau báo cáo. Chưa bổ sung SQLite, phát hiện mâu thuẫn dài hạn hay mô hình mới. Những thay đổi trong bản này có hỗ trợ của AI, nhóm nên rà soát và ghi nhận theo quy định môn học.
