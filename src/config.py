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

# TTS Engine: "vieneu" (100% local VieNeu-TTS v3 Turbo, tự fallback Piper) | "piper" | "edge"
TTS_ENGINE = os.getenv("TTS_ENGINE", "vieneu").strip().lower()
VIENEU_MODE = os.getenv("VIENEU_MODE", "v3turbo").strip().lower()
VIENEU_VOICE = os.getenv("VIENEU_VOICE", "").strip()
EDGE_TTS_VOICE = os.getenv("EDGE_TTS_VOICE", "vi-VN-NamMinhNeural").strip()
EDGE_TTS_RATE = os.getenv("EDGE_TTS_RATE", "+10%").strip()

def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


# Tính năng nâng cao (mặc định tắt để giữ độ trễ thấp trên CPU/model 3B; bật khi dùng GPU/7B+)
ENABLE_ADAPTIVE_QUESTIONING = _env_bool("ENABLE_ADAPTIVE_QUESTIONING", False)
ENABLE_DYNAMIC_CV_PLANNER = _env_bool("ENABLE_DYNAMIC_CV_PLANNER", False)
DYNAMIC_CV_QUESTION_COUNT = max(1, min(8, int(os.getenv("DYNAMIC_CV_QUESTION_COUNT", "6"))))

# Question Planner Provider: "bank" (mặc định offline) | "ollama" | "gemini" | "openai_compat"
PLANNER_PROVIDER = os.getenv("PLANNER_PROVIDER", "bank").strip().lower()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1").strip().rstrip("/")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_PLANNER_MODEL = os.getenv("OPENAI_PLANNER_MODEL", "llama-3.3-70b-versatile").strip()

# Độ dài buổi phỏng vấn do Interviewer chủ động điều phối (mặc định 6-10 lượt gọn gàng)
INTERVIEW_MIN_TURNS = max(2, int(os.getenv("INTERVIEW_MIN_TURNS", "6")))
INTERVIEW_MAX_TURNS = max(INTERVIEW_MIN_TURNS, int(os.getenv("INTERVIEW_MAX_TURNS", "10")))
INTERVIEW_EARLY_STOP_TURNS = max(3, int(os.getenv("INTERVIEW_EARLY_STOP_TURNS", "4")))

TMP_AUDIO_DIR = os.path.join(BASE_DIR, "tmp_audio")
os.makedirs(TMP_AUDIO_DIR, exist_ok=True)
