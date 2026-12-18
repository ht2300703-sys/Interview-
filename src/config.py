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

TMP_AUDIO_DIR = os.path.join(BASE_DIR, "tmp_audio")
os.makedirs(TMP_AUDIO_DIR, exist_ok=True)
