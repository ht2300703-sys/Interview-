"""Kiểm tra tại máy demo, chỉ dùng tài nguyên cục bộ. Không thu mic hoặc gửi CV."""
import argparse
import sys
from pathlib import Path

from src.config import BASE_DIR, OLLAMA_MODEL, TTS_ENGINE, WHISPER_MODEL, PIPER_VOICE_PATH


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--voice", action="store_true", help="Thử tổng hợp câu mẫu ngắn và nhận dạng lại bằng Whisper.")
    args = parser.parse_args()
    try:
        import web_server as web
    except ImportError as exc:
        print(f"[THIẾU] Không nạp được {exc.name}. Kiểm tra requirements.txt trong môi trường đang dùng.")
        return 1
    errors = []
    def check(ok, name, tip):
        print(("[OK] " if ok else "[CẦN KIỂM TRA] ") + name + ("" if ok else " — " + tip))
        if not ok:
            errors.append(name)

    status = web.health()
    check(status["ollama"]["model_ready"], f"Ollama / {OLLAMA_MODEL}", "Kiểm tra ollama list và dịch vụ Ollama.")
    check(status["question_bank_size"] == 125, f"Kho {status['question_bank_size']} câu", "Kiểm tra bản dữ liệu.")
    print("[RAG] " + ("Dense + BM25" if web.retriever.warmup() else "BM25 và xếp lại từ khóa. Chưa dùng Dense."))
    print(f"[Audio] Whisper {WHISPER_MODEL}, TTS cấu hình {TTS_ENGINE}")
    if TTS_ENGINE == "piper":
        check(all(Path(PIPER_VOICE_PATH + ext).is_file() for ext in ("", ".json")),
              "Cặp tệp Piper", "Cần tệp .onnx và .onnx.json cùng tên gốc.")
    if args.voice:
        # Tách đầu ra kiểm thử để không dọn file âm thanh của phiên đang có.
        import tempfile
        from src.audio import tts, stt
        with tempfile.TemporaryDirectory() as td:
            tts.TMP_AUDIO_DIR = td
            audio = str(Path(BASE_DIR) / "data" / "test_audio" / "audio.wav")
            try:
                audio, elapsed = tts.text_to_speech("Em dùng Python để xây dựng hệ thống tìm kiếm tài liệu.")
                check(True, f"Tổng hợp giọng thành công ({elapsed} s)", "")
            except Exception as exc:
                check(False, "TTS", f"{type(exc).__name__}. Thử Whisper bằng WAV có sẵn.")
            result = stt.transcribe_audio(audio, language="vi")
            check(result.status == "ok" and bool(result.text.strip()), f"Whisper ({result.status})",
                  "Kiểm tra model trong cache và WHISPER_DEVICE.")
    else:
        print("Muốn thử âm thanh thật từ TTS qua Whisper, chạy python check_demo.py --voice.")
    print("Kiểm tra này chưa xác nhận hội thoại đầy đủ, micro, độ chính xác hay chất lượng chấm.")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
