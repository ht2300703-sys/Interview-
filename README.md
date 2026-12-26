# InterSim: hệ thống luyện phỏng vấn kỹ thuật bằng giọng nói chạy cục bộ

InterSim nhận đầu vào gồm vị trí ứng tuyển, cấp độ kinh nghiệm, hồ sơ CV/JD và câu trả lời bằng giọng nói hoặc văn bản của ứng viên. Hệ thống trả về câu hỏi nối tiếp theo ngữ cảnh dự án, giọng đọc phản hồi và báo cáo chấm điểm Rubric 4 tiêu chí. Toàn bộ luồng suy luận chạy cục bộ trên máy cá nhân qua Ollama, `faster-whisper`, Piper TTS và SQLite, không gọi dịch vụ cloud ngoài.

## Thành phần hệ thống

| Thành phần | Vai trò | File |
| :--- | :--- | :--- |
| CV/JD Analyzer | Đọc CV (PDF, DOCX, TXT, MD), trích xuất dự án, kinh nghiệm, kỹ năng khớp/thiếu và từ khóa công nghệ | `src/agents/analyzer.py`, `src/rag/document_loader.py` |
| Hybrid RAG Retriever | Truy xuất tối đa 8 câu từ kho 125 câu (16 chủ đề) bằng BM25, Dense `paraphrase-multilingual-MiniLM-L12-v2`, RRF và trọng số cấp độ | `src/rag/retriever.py`, `data/question_bank.json` |
| STT & Post-Correction | Nhận dạng giọng nói bằng `faster-whisper` (`int8` + VAD), chuẩn hóa thuật ngữ IT có kiểm tra ngưỡng chỉnh sửa và giữ đại từ | `src/audio/stt.py`, `src/audio/post_correction.py` |
| Interviewer Agent | Điều phối hội thoại 5 pha (khởi động, đào sâu, hành vi STAR, động lực, hỏi ngược) và cập nhật bộ nhớ phiên | `src/agents/interviewer.py`, `src/agents/memory.py` |
| TTS Engine | Chuyển câu hỏi thành tệp WAV bằng Piper (hoặc VieNeu-TTS tùy chọn), đặt tên tệp theo mã phiên để tránh ghi đè | `src/audio/tts.py` |
| Rubric Evaluator | Chấm 4 tiêu chí bằng LLM kèm kiểm tra schema `Pydantic`, lọc câu phủ định Red Flag và áp trần điểm theo lỗi nghiêm trọng | `src/agents/evaluator.py` |
| Web Studio & Session Store | Phục vụ giao diện web qua FastAPI, lưu phiên bằng SQLite (`SESSION_DB_PATH`), khóa theo phiên và khôi phục sau khi tải lại trang | `web_server.py`, `web/index.html`, `web/app.js` |
| MCP Server | Cung cấp 4 công cụ độc lập qua JSON-RPC 2.0 (`stdio`): `search_question_bank`, `analyze_cv_jd_tool`, `get_interview_session`, `evaluate_session_rubric` | `src/mcp_server.py` |

## Cài đặt môi trường

Yêu cầu Python 3.12, Ollama và kết nối Internet cho bước tải thư viện cùng trọng số lần đầu.

### 1. Tạo môi trường ảo và cấu hình `.env`

Trên Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
test -f .env || cp .env.example .env
```

Trên Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Nếu máy không có GPU NVIDIA, đặt `WHISPER_DEVICE=cpu` và `WHISPER_COMPUTE_TYPE=int8` trong `.env`.

### 2. Tải model cục bộ

Kéo model ngôn ngữ cho Ollama (khớp `OLLAMA_MODEL` trong `.env`):

```bash
ollama pull qwen2.5:3b
ollama list
```

Tải trước trọng số `faster-whisper` và model nhúng Dense (tùy chọn; nếu bỏ qua, bộ truy xuất tự dùng BM25). Đặt `HF_HUB_OFFLINE=0` trong bước tải lần đầu, sau đó ứng dụng tự mặc định `HF_HUB_OFFLINE=1`:

```bash
HF_HUB_OFFLINE=0 python -c "from faster_whisper.utils import download_model; download_model('large-v3-turbo')"
HF_HUB_OFFLINE=0 python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', device='cpu')"
```

Tải model giọng tiếng Việt cho Piper TTS đặt vào `models/piper/`:

```bash
mkdir -p models/piper
wget -O models/piper/vi_VN-vais1000-medium.onnx \
  https://huggingface.co/rhasspy/piper-voices/resolve/main/vi/vi_VN/vais1000/medium/vi_VN-vais1000-medium.onnx
wget -O models/piper/vi_VN-vais1000-medium.onnx.json \
  https://huggingface.co/rhasspy/piper-voices/resolve/main/vi/vi_VN/vais1000/medium/vi_VN-vais1000-medium.onnx.json
```

## Chạy ứng dụng

### Web Studio (chính)

Khởi động Ollama rồi kiểm tra cấu hình và chạy máy chủ FastAPI:

```bash
./start_ollama.sh --bg        # Trên Windows: chạy `ollama serve` ở cửa sổ riêng
python check_demo.py --voice
python web_server.py --port 8000
```

Mở trình duyệt tại `http://127.0.0.1:8000`. Thêm cờ `--lan` nếu cần truy cập từ điện thoại trong cùng mạng LAN qua HTTPS tự ký để cấp quyền micro.

### MCP Server độc lập

```bash
python src/mcp_server.py
```

Máy chủ đọc thông điệp JSON-RPC 2.0 từ `stdin` và trả kết quả ra `stdout`, dùng chung kho câu hỏi và tệp SQLite phiên với máy chủ web.

### Đóng gói Docker

```bash
docker build -t intersim .
docker run --rm -p 8000:8000 intersim
```

`Dockerfile` đặt sẵn `HF_HUB_OFFLINE=1`; khi chạy trong container cần gắn thư mục chứa model cục bộ và cấu hình địa chỉ `OLLAMA_BASE_URL` phù hợp với mạng host.

## Kiểm thử và benchmark

Chạy toàn bộ kiểm thử tự động offline (không cần Internet hay GPU; đồng bộ với `.github/workflows/ci.yml`):

```bash
python -m unittest discover -s tests -v
node tests/web_mic.cjs
```

Chạy benchmark truy xuất câu hỏi và đánh giá ASR/End-to-End:

```bash
python -m benchmarks.run_benchmarks --rag-only
python -m benchmarks.run_benchmarks --manifest data/real_audio/manifest.json --asr-models large-v3-turbo
```

Kết quả đo truy xuất trên kho 125 câu được lưu tại `benchmarks/results/demo_125/rag_benchmark.json`. Các tệp nằm ở cấp trên trong `benchmarks/results/` là kết quả lịch sử của giai đoạn thử nghiệm trước.

## Hạn chế

- Kho 125 câu hỏi phân bố chưa đều giữa 16 chủ đề (ví dụ `RAG` và `LLM` có 14 câu mỗi chủ đề trong khi `Infrastructure as Code` có 1 câu); bộ kiểm thử truy xuất trong `benchmarks/results/demo_125/rag_benchmark.json` mới có nhãn cho 7/16 chủ đề và chạy ở chế độ chỉ có BM25 (`dense_available=false`).
- Model mặc định `qwen2.5:3b` (Q4_K_M, 1,9 GB) được chọn để chạy chung VRAM 6 GB với Whisper, nhưng có thể bỏ sót chi tiết nằm ở cuối câu trả lời dài khi chấm Rubric.
- Cơ chế khóa theo phiên (`_session_locks`) và lưu trữ SQLite chỉ phục vụ một tiến trình máy chủ; chưa có xác thực người dùng, hàng đợi GPU hay đo tải đồng thời nhiều người dùng.
- Điểm Rubric do mô hình sinh chưa được đối chiếu độ tương đồng với điểm chấm của người phỏng vấn thật.
