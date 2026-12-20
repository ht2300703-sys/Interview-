import os
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "large-v3-turbo")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cuda")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

PIPER_VOICE_PATH = os.getenv(
    "PIPER_VOICE_PATH",
    os.path.join(BASE_DIR, "models", "piper", "vi_VN-vais1000-medium.onnx"),
)

def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


# Tính năng nâng cao (mặc định tắt để giữ độ trễ thấp trên CPU/model 3B; bật khi dùng GPU/7B+)
ENABLE_ADAPTIVE_QUESTIONING = _env_bool("ENABLE_ADAPTIVE_QUESTIONING", False)
ENABLE_DYNAMIC_CV_PLANNER = _env_bool("ENABLE_DYNAMIC_CV_PLANNER", False)
DYNAMIC_CV_QUESTION_COUNT = max(1, min(5, int(os.getenv("DYNAMIC_CV_QUESTION_COUNT", "3"))))

TMP_AUDIO_DIR = os.path.join(BASE_DIR, "tmp_audio")
os.makedirs(TMP_AUDIO_DIR, exist_ok=True)
