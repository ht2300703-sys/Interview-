# CS311 · Hệ thống luyện phỏng vấn kỹ thuật bằng giọng nói

Bản phục vụ bảo vệ ngày 24/12/2026, dựa trên ZIP có mã 97f369a. Đọc **CS311_Ban_giao.md** để xem kết quả thực tế, giới hạn kiểm thử và kịch bản demo 3 phút. Không dùng số liệu benchmark cũ để mô tả bản mới.

## Chạy trên máy đã chuẩn bị

Dùng Python 3.12 trong môi trường của nhóm. Khởi động Ollama với model cục bộ có trong ollama list. Kiểm tra các giá trị trong .env.example trước khi tạo .env, đặc biệt là đường dẫn giọng đọc và tên model. Biến môi trường đã đặt có thể ghi đè tệp .env.

    python check_demo.py --voice
    python web_server.py --port 8001

Mở http://127.0.0.1:8001. Giao diện Web hỗ trợ CV PDF có chữ, DOCX, TXT và MD. Chế độ mic thủ công là mặc định. Rảnh tay vẫn gửi file âm thanh đến Whisper. Nhánh chữ dùng quy tắc chuẩn hóa, không đo tốc độ nói. Giao diện Gradio tùy chọn chạy với python app.py và dùng CV PDF.

## Cài mới nếu chưa có môi trường

Bước tải thư viện và trọng số cần Internet. Thực hiện **trước khi demo**, trong thư mục dự án và với đúng tài khoản sẽ chạy. Tránh ghi đè môi trường hoặc .env đã dùng ổn định.

### 1. Môi trường và Ollama

Trên Windows PowerShell với Python 3.12 đã cài:

    py -3.12 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt
    if (-not (Test-Path .env)) { Copy-Item .env.example .env }

Trên Linux dùng Python 3.12:

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    test -f .env || cp .env.example .env

Nếu đã có môi trường nhóm, kiểm tra gói còn thiếu trước khi cập nhật. Chưa xác minh cài sạch toàn bộ requirements trên mọi nền tảng. Máy chỉ dùng CPU có thể dùng WHISPER_DEVICE=cpu, WHISPER_COMPUTE_TYPE=int8. Nếu giữ VieNeu đã chuẩn bị trước, dùng TTS_ENGINE=vieneu và cài thêm gói vieneu>=3.9.0 nếu cần. Mặc định bản demo chọn Piper.

Cài Ollama bằng bộ cài cho hệ điều hành và khởi động dịch vụ. Nếu chưa chạy, dùng ollama serve ở cửa sổ riêng. Kiểm tra tên model trùng OLLAMA_MODEL trong .env.

    ollama pull qwen2.5:3b
    ollama list

### 2. Nạp sẵn Whisper và Dense

Nếu máy chưa có model, chạy ở terminal có Internet, bên ngoài tiến trình ứng dụng. Đổi large-v3-turbo thành đúng WHISPER_MODEL được chọn. Khi dùng đường dẫn cục bộ có sẵn, bỏ qua bước tải tương ứng. Dense là tùy chọn, nếu thiếu sẽ dùng BM25 và xếp lại từ khóa.

    python -c "from faster_whisper.utils import download_model; download_model('large-v3-turbo')"
    python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', device='cpu')"

### Bước 3: Tải model giọng tiếng Việt cho Piper TTS
```bash
mkdir -p models/piper
wget -O models/piper/vi_VN-vais1000-medium.onnx \
  https://huggingface.co/rhasspy/piper-voices/resolve/main/vi/vi_VN/vais1000/medium/vi_VN-vais1000-medium.onnx
wget -O models/piper/vi_VN-vais1000-medium.onnx.json \
  https://huggingface.co/rhasspy/piper-voices/resolve/main/vi/vi_VN/vais1000/medium/vi_VN-vais1000-medium.onnx.json
```


Trên Windows có thể tải hai tệp từ các URL trên và đặt trong models/piper. Chỉ dùng lệnh wget khi chưa có tệp, tránh ghi đè giọng đọc hiện tại. Kiểm tra PIPER_VOICE_PATH. Không có trọng số kèm theo kho mã nguồn.

## Kiểm thử và báo cáo

    python -B -m unittest discover -s tests -v
    node tests/web_mic.cjs
    python -m benchmarks.run_benchmarks --rag-only

Node chỉ cần cho mô phỏng mic. Chạy từ thư mục dự án. Lần benchmark mới ghi vào benchmarks/runs theo thời gian. Để đo đầy đủ với giọng thật, chuẩn bị JSON dạng mảng, mỗi phần tử gồm id, wav_path, reference, language, context và it_terms (mảng). Dùng dữ liệu được phép xử lý. Các tệp kết quả có thể chứa nội dung lời nói.

    python -m benchmarks.run_benchmarks --manifest data/real_audio/manifest.json --asr-models large-v3-turbo

Nếu không có manifest, chương trình dùng Piper tổng hợp mẫu. Tách số liệu tổng hợp khỏi số liệu người thật. Kết quả tại benchmarks/results/demo_125 là phép đo truy xuất và log kiểm thử của bản này. Các tập tin ở cấp trên là kết quả lịch sử. Độ trễ toàn lượt trong script là tổng ước lượng các khâu, không bao gồm mọi chi phí từ micro đến loa.

## Ghi chú thiết kế

Ba vai trò Analyzer, Interviewer và Evaluator dùng chung Ollama qua HTTP trên máy cục bộ. JSON có 125 câu thuộc 16 chủ đề. Kế hoạch Web lấy tối đa 8 câu theo vai trò và có thể ghép thêm câu từ planner Ollama. Quy tắc chọn câu dùng checklist, điểm từng lượt và lịch sử. Mã câu được giữ trước khi chuyển lượt để đối chiếu khi chấm. Phiên nằm trong RAM, tài liệu và âm thanh tạm có vòng đời riêng. Chỉ demo trên máy được kiểm soát. Tránh đưa nội dung thật hoặc dữ liệu nhạy cảm lên GitHub.

Tài liệu trong HANDOVER.md và CHANGELOG_UPGRADE.md phản ánh các giai đoạn cũ. Bản này đã bỏ các provider ngoài, mặc định chỉ dùng kho cho planner và Piper cho TTS. Thông tin Git, yêu cầu môn học, phân công và quyền công bố phải do nhóm xác nhận.
