# Voice-Enabled Multi-Agent Technical Interviewer (CS311 - UIT)

Hệ thống Đa tác nhân Phỏng vấn Kỹ thuật bằng Giọng nói chạy **100% Local (Offline, Zero Cloud API)**:
- **STT:** `faster-whisper` (`small`, int8, tích hợp sẵn Silero VAD)
- **LLM:** `Ollama` (`qwen2.5:3b` — tối ưu cho RTX 3050 6GB VRAM)
- **TTS:** `Piper TTS` (`vi_VN-vais1000-medium.onnx` — tiếng Việt 100% offline)

## Cài đặt nhanh (100% Local)

### Bước 1: Cài Ollama và tải model LLM
```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen2.5:3b
```

### Bước 2: Cài môi trường Python
```bash
cd /home/huy-impossible/cs311-voice-interviewer
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### Bước 3: Tải model giọng tiếng Việt cho Piper TTS (1 lần duy nhất)
```bash
mkdir -p models/piper
wget -O models/piper/vi_VN-vais1000-medium.onnx \
  https://huggingface.co/rhasspy/piper-voices/resolve/main/vi/vi_VN/vais1000/medium/vi_VN-vais1000-medium.onnx
wget -O models/piper/vi_VN-vais1000-medium.onnx.json \
  https://huggingface.co/rhasspy/piper-voices/resolve/main/vi/vi_VN/vais1000/medium/vi_VN-vais1000-medium.onnx.json
```

### Bước 4: Chạy ứng dụng
```bash
python app.py
```
