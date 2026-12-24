import os
import re
from dotenv import load_dotenv

load_dotenv()
# Mặc định chỉ đọc model đã tải sẵn; set HF_HUB_OFFLINE=0 khi cần tải cache lần đầu trên máy mới.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
HF_OFFLINE = os.environ.get("HF_HUB_OFFLINE", "1").strip().lower() not in ("0", "false", "no")
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

def local_ollama_url(value: str) -> str:
    url = value.strip().rstrip("/")
    if not re.fullmatch(r"https?://(?:localhost|127\.0\.0\.1|\[::1\])(?::[0-9]{1,5})?", url):
        raise ValueError("CS311 chỉ cho phép Ollama trên localhost, 127.0.0.1 hoặc [::1].")
    return url



BASE_DIR = os.path.dirname(os.path.dirname(__file__))

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "large-v3-turbo")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cuda")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")

OLLAMA_BASE_URL = local_ollama_url(os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

if "cloud" in OLLAMA_MODEL.lower():
    raise ValueError("Hãy chọn model Ollama cục bộ đã tải sẵn.")
PIPER_VOICE_PATH = os.getenv(
    "PIPER_VOICE_PATH",
    os.path.join(BASE_DIR, "models", "piper", "vi_VN-vais1000-medium.onnx"),
)

# TTS Engine: "vieneu" (100% local VieNeu-TTS v3 Turbo, tự fallback Piper) | "piper"
TTS_ENGINE = os.getenv("TTS_ENGINE", "piper").strip().lower()
VIENEU_MODE = os.getenv("VIENEU_MODE", "v3turbo").strip().lower()
VIENEU_VOICE = os.getenv("VIENEU_VOICE", "").strip()
if TTS_ENGINE not in {"piper", "vieneu"}:
    raise ValueError("TTS_ENGINE chỉ hỗ trợ piper hoặc vieneu trong bản CS311.")
if not os.path.isabs(PIPER_VOICE_PATH):
    PIPER_VOICE_PATH = os.path.join(BASE_DIR, PIPER_VOICE_PATH)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


# Tính năng nâng cao (mặc định tắt để giữ độ trễ thấp trên CPU/model 3B; bật khi dùng GPU/7B+)
ENABLE_ADAPTIVE_QUESTIONING = _env_bool("ENABLE_ADAPTIVE_QUESTIONING", False)
ENABLE_DYNAMIC_CV_PLANNER = _env_bool("ENABLE_DYNAMIC_CV_PLANNER", False)
DYNAMIC_CV_QUESTION_COUNT = max(1, min(8, int(os.getenv("DYNAMIC_CV_QUESTION_COUNT", "6"))))

PLANNER_PROVIDER = os.getenv("PLANNER_PROVIDER", "bank").strip().lower()
if PLANNER_PROVIDER not in {"bank", "ollama"}:
    raise ValueError("PLANNER_PROVIDER chỉ hỗ trợ bank hoặc ollama trong bản CS311.")

# Độ dài buổi phỏng vấn do Interviewer chủ động điều phối (mặc định 6-10 lượt gọn gàng)
INTERVIEW_MIN_TURNS = max(2, int(os.getenv("INTERVIEW_MIN_TURNS", "6")))
INTERVIEW_MAX_TURNS = max(INTERVIEW_MIN_TURNS, int(os.getenv("INTERVIEW_MAX_TURNS", "10")))
INTERVIEW_EARLY_STOP_TURNS = max(3, int(os.getenv("INTERVIEW_EARLY_STOP_TURNS", "4")))

TMP_AUDIO_DIR = os.path.join(BASE_DIR, "tmp_audio")
os.makedirs(TMP_AUDIO_DIR, exist_ok=True)
SESSION_DB_PATH = os.getenv("SESSION_DB_PATH", os.path.join(TMP_AUDIO_DIR, "sessions.db"))
