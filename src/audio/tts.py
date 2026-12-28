import glob
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
import wave

from src.config import (
    PIPER_VOICE_PATH,
    TMP_AUDIO_DIR,
    TTS_ENGINE,
    VIENEU_MODE,
    VIENEU_VOICE,
)

# Code-Switching G2P Normalization (~55 thuật ngữ IT phổ biến cho Piper tiếng Việt)
IT_PRONUNCIATION_MAP: dict[str, str] = {
    "Machine Learning": "mơ sin lơn nin",
    "Deep Learning": "đíp lơn nin",
    "AI Engineer": "ây ai en gi nia",
    "Software Engineer": "sóp que en gi nia",
    "Data Engineer": "đa ta en gi nia",
    "Self-Attention": "seo ờ ten sờn",
    "Cross-Encoder": "cờ rót s en cốt đơ",
    "Bi-Encoder": "bai en cốt đơ",
    "Fine-tuning": "phai tu ninh",
    "KV Cache": "cây vi két",
    "Event Loop": "i ven lúp",
    "cybersecurity": "xai bờ scu ri ti",
    "Microservices": "mai cờ rô sơ vít",
    "Quantization": "quan tai dây sần",
    "Overfitting": "âu vơ phít tinh",
    "PostgreSQL": "pốt gờ rét ét qui eo",
    "TensorFlow": "ten sơ phờ lâu",
    "Kubernetes": "cu bơ nét tít",
    "Hackathon": "hắc ca thon",
    "Assistant": "ờ sít tần",
    "Transformer": "chan phom mơ",
    "LangGraph": "lang gờ ráp",
    "LangChain": "lang trên",
    "FastAPI": "phát ây pi ai",
    "PyTorch": "pai tót",
    "MongoDB": "mông gô đi bi",
    "Embedding": "em bét đinh",
    "Framework": "phờ rêm sguốc",
    "Developer": "đi ve lớp pơ",
    "Fullstack": "phun sờ tách",
    "Engineer": "en gi nia",
    "Reranker": "ri ranh cơ",
    "Chunking": "chăn kinh",
    "Pipeline": "pai lai",
    "Database": "đa ta bây",
    "Frontend": "phờ răn en",
    "Backend": "bách en",
    "Latency": "lây tần xi",
    "Whisper": "guýt pơ",
    "Dropout": "đờ róp ao",
    "Precision": "pờ ri xi dần",
    "Recall": "ri côn",
    "Ollama": "ô la ma",
    "Docker": "đóc cơ",
    "Python": "pai thờn",
    "Prompt": "pờ rom",
    "Vector": "véc tơ",
    "Token": "tô cần",
    "Agent": "ây dần",
    "Redis": "re đít",
    "Cloud": "cờ lao",
    "Cache": "két",
    "Linux": "li nắc",
    "Piper": "pai pơ",
    "Async": "ơ sin",
    "QLoRA": "qui lo ra",
    "LoRA": "lo ra",
    "FAISS": "phe ét",
    "GGUF": "gi gi iu ép",
    "CUDA": "cu đa",
    "VRAM": "vi ram",
    "INT8": "in tám",
    "INT4": "in bốn",
    "BM25": "bi em hai lăm",
    "JSON": "dây sơn",
    "REST": "rét",
    "gRPC": "gi a pi xi",
    "CI/CD": "xi ai xi đi",
    "Java": "gia va",
    "Git": "gít",
    "RAG": "rắc",
    "RRF": "a a ép",
    "LLM": "eo eo em",
    "NLP": "en eo pi",
    "API": "ây pi ai",
    "SQL": "ét qui eo",
    "CPU": "xi pi iu",
    "GPU": "gi pi iu",
    "WER": "vê e rờ",
    "VAD": "vê a đê",
    "TTS": "ti ti ét",
    "STT": "ét ti ti",
    "ASR": "ây ét a",
    "AI": "ây ai",
}

_SORTED_TERMS = sorted(IT_PRONUNCIATION_MAP.keys(), key=len, reverse=True)
_LOWER_LOOKUP = {k.lower(): v for k, v in IT_PRONUNCIATION_MAP.items()}
_COMBINED_PATTERN = re.compile(
    "|".join(r"\b" + re.escape(t) + r"\b" for t in _SORTED_TERMS),
    flags=re.IGNORECASE,
)

_piper_voice_cache: dict[str, object] = {}
_piper_lock = threading.Lock()
_vieneu_cache: dict[str, object] = {}
_vieneu_lock = threading.Lock()


def _find_piper_bin() -> str:
    venv_piper = os.path.join(os.path.dirname(sys.executable), "piper")
    if os.path.exists(venv_piper):
        return venv_piper
    found = shutil.which("piper")
    if found:
        return found
    raise FileNotFoundError("Không tìm thấy lệnh 'piper'. Hãy cài piper-tts trong .venv.")


def _clean_text_for_voice(text: str) -> str:
    """Làm sạch ký tự markdown cho giọng đọc, giữ nguyên thuật ngữ tiếng Anh/IT."""
    cleaned = re.sub(r"[*_`#>(){}\[\]|]+", " ", text or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _normalize_text_for_tts(text: str) -> str:
    text = re.sub(r"[*_`#>(){}\[\]|]+", " ", text or "")
    text = _COMBINED_PATTERN.sub(lambda m: _LOWER_LOOKUP.get(m.group(0).lower(), m.group(0)), text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _cleanup_old_tts_files(keep: int = 20, prefix: str = "tts_") -> None:
    files = sorted(
        glob.glob(os.path.join(TMP_AUDIO_DIR, f"{prefix}*.wav"))
        + glob.glob(os.path.join(TMP_AUDIO_DIR, f"{prefix}*.mp3")),
        key=os.path.getmtime,
    )
    for old_f in files[:-keep]:
        try:
            os.remove(old_f)
        except OSError:
            pass


def _synthesize_vieneu(text: str, output_path: str, mode: str, voice_name: str = "") -> bool:
    """Tổng hợp giọng nói 100% local bằng VieNeu-TTS (ONNX trên CPU hoặc PyTorch trên GPU)."""
    try:
        from vieneu import Vieneu

        with _vieneu_lock:
            engine = _vieneu_cache.get(mode)
            if engine is None:
                engine = Vieneu(mode=mode)
                _vieneu_cache[mode] = engine
            voice_arg = voice_name or None
            audio = engine.infer(text, voice=voice_arg)
            engine.save(audio, output_path)
        return os.path.exists(output_path) and os.path.getsize(output_path) > 44
    except Exception as exc:
        print(f"[TTS] VieNeu-TTS ({mode}) lỗi, chuyển fallback sang Piper: {exc}", file=sys.stderr)
        if os.path.exists(output_path):
            try:
                os.remove(output_path)
            except OSError:
                pass
        return False


def _synthesize_in_process(text: str, voice_path: str, output_path: str) -> bool:
    try:
        from piper.voice import PiperVoice
        from piper.config import SynthesisConfig

        with _piper_lock:
            voice = _piper_voice_cache.get(voice_path)
            if voice is None:
                voice = PiperVoice.load(voice_path, use_cuda=False)
                _piper_voice_cache[voice_path] = voice
            syn_cfg = SynthesisConfig(length_scale=0.95, noise_scale=0.667)
            with wave.open(output_path, "wb") as wav_file:
                voice.synthesize_wav(text, wav_file, syn_config=syn_cfg)
        return os.path.exists(output_path) and os.path.getsize(output_path) > 44
    except Exception:
        return False


def text_to_speech(
    text: str,
    voice_path: str = PIPER_VOICE_PATH,
    engine: str | None = None,
    session_prefix: str = "",
) -> tuple[str, float]:
    """Chuyển văn bản sang giọng nói: mặc định Piper. VieNeu có thể dùng Piper dự phòng."""
    t0 = time.perf_counter()
    selected_engine = (engine or TTS_ENGINE or "piper").strip().lower()

    if selected_engine not in {"piper", "vieneu"}:
        raise ValueError("Chỉ hỗ trợ TTS cục bộ.")
    clean_text = _clean_text_for_voice(text)
    if not clean_text or not re.search(r"\w", clean_text):
        raise ValueError("Nội dung văn bản rỗng, không thể chuyển sang giọng nói.")

    safe_prefix = re.sub(r"[^A-Za-z0-9_-]", "", session_prefix or "")[:16]
    file_prefix = f"tts_{safe_prefix}_" if safe_prefix else "tts_"

    def _cleanup() -> None:
        if safe_prefix:
            _cleanup_old_tts_files(keep=12, prefix=file_prefix)
            _cleanup_old_tts_files(keep=80, prefix="tts_")
        else:
            _cleanup_old_tts_files(keep=20, prefix="tts_")

    if selected_engine == "vieneu":
        wav_path = os.path.join(TMP_AUDIO_DIR, f"{file_prefix}{uuid.uuid4().hex[:8]}.wav")
        if _synthesize_vieneu(clean_text, wav_path, mode=VIENEU_MODE, voice_name=VIENEU_VOICE):
            _cleanup()
            return wav_path, round(time.perf_counter() - t0, 2)

    if not os.path.exists(voice_path):
        raise FileNotFoundError(
            f"TTS ({selected_engine}) không khả dụng và chưa tìm thấy model Piper tại: {voice_path}. "
            "Hãy kiểm tra cài đặt hoặc tải model vi_VN-vais1000-medium.onnx."
        )

    cleaned = _normalize_text_for_tts(text)
    filename = f"{file_prefix}{uuid.uuid4().hex[:8]}.wav"
    output_path = os.path.join(TMP_AUDIO_DIR, filename)

    ok = _synthesize_in_process(cleaned, voice_path, output_path)
    if not ok:
        piper_bin = _find_piper_bin()
        subprocess.run(
            [
                piper_bin,
                "--model", voice_path,
                "--output_file", output_path,
                "--length_scale", "1.25",
                "--sentence_silence", "0.3",
                "--noise_scale", "0.676",
            ],
            input=cleaned.encode("utf-8"),
            check=True,
            timeout=30,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    _cleanup()
    latency = round(time.perf_counter() - t0, 2)
    return output_path, latency
