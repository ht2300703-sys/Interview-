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

from src.config import PIPER_VOICE_PATH, TMP_AUDIO_DIR

# Code-Switching G2P Normalization (~55 thuật ngữ IT phổ biến cho Piper tiếng Việt)
IT_PRONUNCIATION_MAP: dict[str, str] = {
    "Machine Learning": "mơ sin lơn ninh",
    "Deep Learning": "đíp lơn ninh",
    "AI Engineer": "ây ai en gi nia",
    "Software Engineer": "sóp que en gi nia",
    "Data Engineer": "đa ta en gi nia",
    "Self-Attention": "seo ớt ten sần",
    "Cross-Encoder": "cờ rót en cốt đơ",
    "Bi-Encoder": "bai en cốt đơ",
    "Fine-tuning": "phai tu ninh",
    "KV Cache": "cây vi két",
    "Event Loop": "i ven lúp",
    "Microservices": "mai cờ rô sơ vít",
    "Quantization": "quan tai dây sần",
    "Overfitting": "âu vơ phít tinh",
    "PostgreSQL": "pốt gờ rét ét qui eo",
    "TensorFlow": "ten sơ phờ lâu",
    "Kubernetes": "cu bơ nét tít",
    "Transformer": "chan phom mơ",
    "LangGraph": "lang gờ ráp",
    "LangChain": "lang trên",
    "FastAPI": "phát ây pi ai",
    "PyTorch": "pai tót",
    "MongoDB": "mông gô đi bi",
    "Embedding": "em bét đinh",
    "Framework": "phờ rêm guốc",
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
    "Python": "pai thơn",
    "Prompt": "pờ rom",
    "Vector": "véc tơ",
    "Token": "tô cần",
    "Agent": "ây dần",
    "Redis": "re đít",
    "Cloud": "cờ lao",
    "Cache": "két",
    "Linux": "li nắc",
    "Piper": "pai pơ",
    "Async": "ơ sinh",
    "QLoRA": "qui lo ra",
    "LoRA": "lo ra",
    "FAISS": "phây ét",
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


def _find_piper_bin() -> str:
    venv_piper = os.path.join(os.path.dirname(sys.executable), "piper")
    if os.path.exists(venv_piper):
        return venv_piper
    found = shutil.which("piper")
    if found:
        return found
    raise FileNotFoundError("Không tìm thấy lệnh 'piper'. Hãy cài piper-tts trong .venv.")


def _normalize_text_for_tts(text: str) -> str:
    text = re.sub(r"[*_`#>(){}\[\]|]+", " ", text or "")
    text = _COMBINED_PATTERN.sub(lambda m: _LOWER_LOOKUP.get(m.group(0).lower(), m.group(0)), text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _cleanup_old_tts_files(keep: int = 20) -> None:
    files = sorted(glob.glob(os.path.join(TMP_AUDIO_DIR, "tts_*.wav")), key=os.path.getmtime)
    for old_f in files[:-keep]:
        try:
            os.remove(old_f)
        except OSError:
            pass


def _synthesize_in_process(text: str, voice_path: str, output_path: str) -> bool:
    try:
        from piper.voice import PiperVoice
        from piper.config import SynthesisConfig

        with _piper_lock:
            voice = _piper_voice_cache.get(voice_path)
            if voice is None:
                voice = PiperVoice.load(voice_path, use_cuda=False)
                _piper_voice_cache[voice_path] = voice
            syn_cfg = SynthesisConfig(length_scale=1.18, noise_scale=0.5)
            with wave.open(output_path, "wb") as wav_file:
                voice.synthesize_wav(text, wav_file, syn_config=syn_cfg)
        return os.path.exists(output_path) and os.path.getsize(output_path) > 44
    except Exception:
        return False


def text_to_speech(text: str, voice_path: str = PIPER_VOICE_PATH) -> tuple[str, float]:
    """Chuyển văn bản tiếng Việt sang file wav 100% offline bằng Piper TTS (ưu tiên in-process cache)."""
    t0 = time.perf_counter()
    if not os.path.exists(voice_path):
        raise FileNotFoundError(
            f"Chưa tìm thấy model giọng nói Piper tại: {voice_path}. "
            "Hãy tải model vi_VN-vais1000-medium.onnx theo hướng dẫn trong README.md."
        )

    cleaned = _normalize_text_for_tts(text)
    if not cleaned or not re.search(r"\w", cleaned):
        raise ValueError("Nội dung văn bản rỗng, không thể chuyển sang giọng nói.")

    filename = f"tts_{uuid.uuid4().hex[:8]}.wav"
    output_path = os.path.join(TMP_AUDIO_DIR, filename)

    ok = _synthesize_in_process(cleaned, voice_path, output_path)
    if not ok:
        piper_bin = _find_piper_bin()
        subprocess.run(
            [
                piper_bin,
                "--model", voice_path,
                "--output_file", output_path,
                "--length_scale", "1.18",
                "--sentence_silence", "0.35",
                "--noise_scale", "0.5",
            ],
            input=cleaned.encode("utf-8"),
            check=True,
            timeout=30,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    _cleanup_old_tts_files(keep=20)
    latency = round(time.perf_counter() - t0, 2)
    return output_path, latency
