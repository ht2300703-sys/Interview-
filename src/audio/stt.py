import ctypes
import gc
import glob
import os
import re
import sys
import time
from dataclasses import dataclass
import numpy as np
import soundfile as sf


def _preload_venv_cuda_libs() -> None:
    """Nạp tự động libcublas/libcudnn từ .venv để ctranslate2 dùng được GPU không cần set LD_LIBRARY_PATH."""
    site_pkgs = os.path.join(
        os.path.dirname(os.path.dirname(sys.executable)),
        "lib",
        f"python{sys.version_info.major}.{sys.version_info.minor}",
        "site-packages",
        "nvidia",
    )
    for lib_pattern in [
        "cublas/lib/libcublas.so.12",
        "cublas/lib/libcublasLt.so.12",
        "cudnn/lib/libcudnn.so.9",
    ]:
        for path in glob.glob(os.path.join(site_pkgs, lib_pattern)):
            try:
                ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass


_preload_venv_cuda_libs()

from faster_whisper import WhisperModel  # noqa: E402
from src.config import WHISPER_COMPUTE_TYPE, WHISPER_DEVICE, WHISPER_MODEL  # noqa: E402

DEFAULT_HOTWORDS = "AI Engineer RAG LLM Python Docker Redis API Chatbot Machine Learning FastAPI"
DEFAULT_INITIAL_PROMPT = (
    "Phỏng vấn kỹ thuật phần mềm, AI Engineer, Machine Learning, RAG, LLM, API, Python, Docker, Redis, FastAPI."
)

VIETNAMESE_FILLERS = [
    r"\bờm\b", r"\bừm\b", r"\bờ\b", r"\bơ\b", r"\bà\b",
    r"\bkiểu như\b", r"\bthì là\b", r"\bthì\s+thì\b",
    r"\bumm?\b", r"\buhh?\b", r"\buhm\b", r"\berm\b",
]

_model_cache: dict[tuple[str, str, str], WhisperModel] = {}


@dataclass
class STTResult:
    text: str
    duration_sec: float
    wpm: float
    filler_count: int
    latency_sec: float
    detected_language: str = ""
    pause_ratio: float = 0.0
    speech_duration_sec: float = 0.0
    status: str = "ok"  # "ok" | "empty_file" | "too_short" | "silent" | "decode_error"


def _get_model(
    model_name: str | None = None,
    device: str | None = None,
    compute_type: str | None = None,
    local_files_only: bool | None = None,
) -> WhisperModel:
    m_name = model_name or WHISPER_MODEL
    m_dev = device or WHISPER_DEVICE
    m_comp = compute_type or WHISPER_COMPUTE_TYPE
    use_local = (
        os.environ.get("HF_HUB_OFFLINE", "1").strip().lower() not in ("0", "false", "no")
        if local_files_only is None
        else local_files_only
    )
    key = (m_name, m_dev, m_comp)

    if key not in _model_cache:
        try:
            _model_cache[key] = WhisperModel(
                m_name,
                device=m_dev,
                compute_type=m_comp,
                local_files_only=use_local,
            )
        except Exception:
            if m_dev != "cpu":
                cpu_key = (m_name, "cpu", "int8")
                if cpu_key not in _model_cache:
                    _model_cache[cpu_key] = WhisperModel(
                        m_name,
                        device="cpu",
                        compute_type="int8",
                        local_files_only=use_local,
                    )
                return _model_cache[cpu_key]
            raise
    return _model_cache[key]


def unload_whisper_model() -> None:
    """Giải phóng Whisper model khỏi VRAM/RAM (dùng khi chuyển model trong benchmark)."""
    _model_cache.clear()
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _probe_audio(audio_path: str) -> tuple[float, float, str | None]:
    """Kiểm tra thời lượng và RMS của file audio (hỗ trợ wav/flac qua soundfile và webm/mp3/m4a qua av)."""
    if not audio_path or not os.path.exists(audio_path) or os.path.getsize(audio_path) == 0:
        return 0.0, 0.0, "empty_file"

    try:
        data, sr = sf.read(audio_path, dtype="float32", always_2d=False)
        if data.size == 0 or sr <= 0:
            return 0.0, 0.0, "empty_file"
        duration = float(len(data) / sr)
        rms = float(np.sqrt(np.mean(np.square(data))))
        return duration, rms, None
    except Exception:
        pass

    # Fallback cho định dạng trình duyệt (.webm, .mp3, .m4a, .ogg) bằng PyAV
    try:
        import av
        with av.open(audio_path) as container:
            stream = next((s for s in container.streams if s.type == "audio"), None)
            if stream is None:
                return 0.0, 0.0, "decode_error"
            chunks = []
            sr = stream.rate or 16000
            for frame in container.decode(stream):
                arr = frame.to_ndarray().astype(np.float32)
                if arr.ndim > 1:
                    arr = arr.mean(axis=0)
                if arr.size > 0 and np.max(np.abs(arr)) > 1.5:
                    arr = arr / 32768.0
                chunks.append(arr)
            if not chunks:
                return 0.0, 0.0, "empty_file"
            samples = np.concatenate(chunks)
            duration = float(len(samples) / sr) if sr > 0 else 0.0
            rms = float(np.sqrt(np.mean(np.square(samples)))) if samples.size > 0 else 0.0
            return duration, rms, None
    except Exception:
        return 0.0, 0.0, "decode_error"


def _merged_speech_duration(segments: list, max_duration: float) -> float:
    intervals = []
    for seg in segments:
        start = max(0.0, float(getattr(seg, "start", 0.0)))
        end = min(max_duration, float(getattr(seg, "end", 0.0))) if max_duration > 0 else float(getattr(seg, "end", 0.0))
        if end > start:
            intervals.append((start, end))
    if not intervals:
        return 0.0
    intervals.sort()
    merged = [intervals[0]]
    for s, e in intervals[1:]:
        ls, le = merged[-1]
        if s <= le:
            merged[-1] = (ls, max(le, e))
        else:
            merged.append((s, e))
    return sum(e - s for s, e in merged)


def _count_fillers(text: str) -> int:
    lowered = text.lower()
    return sum(len(re.findall(pattern, lowered)) for pattern in VIETNAMESE_FILLERS)


def transcribe_audio(
    audio_path: str,
    prompt_hint: str | None = None,
    language: str | None = None,
    hotwords: str | None = DEFAULT_HOTWORDS,
    model_name: str | None = None,
    local_files_only: bool | None = None,
) -> STTResult:
    """Chuyển giọng nói sang văn bản 100% local bằng faster-whisper (GPU RTX 3050) + Speech Metrics."""
    t0 = time.perf_counter()
    probed_duration, rms, err_status = _probe_audio(audio_path)

    if err_status is not None:
        return STTResult(
            text="",
            duration_sec=0.0,
            wpm=0.0,
            filler_count=0,
            latency_sec=round(time.perf_counter() - t0, 2),
            pause_ratio=1.0,
            speech_duration_sec=0.0,
            status=err_status,
        )

    if probed_duration < 0.25:
        return STTResult(
            text="",
            duration_sec=round(probed_duration, 2),
            wpm=0.0,
            filler_count=0,
            latency_sec=round(time.perf_counter() - t0, 2),
            pause_ratio=1.0,
            speech_duration_sec=0.0,
            status="too_short",
        )

    if rms < 1e-4:
        return STTResult(
            text="",
            duration_sec=round(probed_duration, 2),
            wpm=0.0,
            filler_count=0,
            latency_sec=round(time.perf_counter() - t0, 2),
            pause_ratio=1.0,
            speech_duration_sec=0.0,
            status="silent",
        )

    initial_prompt = DEFAULT_INITIAL_PROMPT if prompt_hint is None else (prompt_hint or None)
    clean_hotwords = hotwords.strip() if isinstance(hotwords, str) and hotwords.strip() else None
    # Ghép thuật ngữ từ hotwords vào initial_prompt giúp Whisper large-v3-turbo bám thuật ngữ IT tốt hơn hẳn
    if initial_prompt is not None and clean_hotwords:
        extra_terms = [t for t in clean_hotwords.split() if t.lower() not in initial_prompt.lower()][:15]
        if extra_terms:
            initial_prompt = f"{initial_prompt} Thuật ngữ: {', '.join(extra_terms)}."

    # Chuẩn hóa âm lượng (Peak Normalization + Resample 16kHz mono nếu đọc được bằng soundfile) giúp mic nhỏ không bị nhận sai
    transcribe_input: str | np.ndarray = audio_path
    try:
        audio_arr, sr = sf.read(audio_path, dtype="float32", always_2d=False)
        if audio_arr.ndim > 1:
            audio_arr = audio_arr.mean(axis=1)
        peak = float(np.max(np.abs(audio_arr))) if audio_arr.size > 0 else 0.0
        if 1e-4 <= peak < 0.7:
            audio_arr = np.clip(audio_arr * (0.85 / peak), -1.0, 1.0)
        if sr == 16000 and audio_arr.size > 0:
            transcribe_input = audio_arr
    except Exception:
        transcribe_input = audio_path

    try:
        model = _get_model(model_name=model_name, local_files_only=local_files_only)
    except Exception as exc:
        print(f"[STT] Lỗi nạp Whisper model ({model_name or WHISPER_MODEL}): {exc}", file=sys.stderr)
        return STTResult(
            text="",
            duration_sec=round(probed_duration, 2),
            wpm=0.0,
            filler_count=0,
            latency_sec=round(time.perf_counter() - t0, 2),
            pause_ratio=1.0,
            speech_duration_sec=0.0,
            status="model_error",
        )

    try:
        segments, info = model.transcribe(
            transcribe_input,
            language=language,
            beam_size=5,
            best_of=1,
            temperature=0.0,
            condition_on_previous_text=False,
            no_speech_threshold=0.55,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 400, "speech_pad_ms": 200},
            hotwords=clean_hotwords,
            initial_prompt=initial_prompt,
        )
        seg_list = list(segments)
    except ValueError:
        # faster-whisper có thể raise ValueError khi mảng sau VAD hoàn toàn rỗng (chỉ có tiếng ồn nền)
        return STTResult(
            text="",
            duration_sec=round(probed_duration, 2),
            wpm=0.0,
            filler_count=0,
            latency_sec=round(time.perf_counter() - t0, 2),
            pause_ratio=1.0,
            speech_duration_sec=0.0,
            status="silent",
        )
    except Exception:
        return STTResult(
            text="",
            duration_sec=round(probed_duration, 2),
            wpm=0.0,
            filler_count=0,
            latency_sec=round(time.perf_counter() - t0, 2),
            pause_ratio=1.0,
            speech_duration_sec=0.0,
            status="decode_error",
        )

    duration = float(getattr(info, "duration", 0.0) or 0.0)
    if duration <= 0.0:
        duration = probed_duration

    dur_after_vad = getattr(info, "duration_after_vad", None)
    if dur_after_vad is not None and float(dur_after_vad) == 0.0:
        return STTResult(
            text="",
            duration_sec=round(duration, 2),
            wpm=0.0,
            filler_count=0,
            latency_sec=round(time.perf_counter() - t0, 2),
            detected_language=getattr(info, "language", ""),
            pause_ratio=1.0,
            speech_duration_sec=0.0,
            status="silent",
        )

    text = " ".join(seg.text.strip() for seg in seg_list if seg.text and seg.text.strip()).strip()
    if not text:
        return STTResult(
            text="",
            duration_sec=round(duration, 2),
            wpm=0.0,
            filler_count=0,
            latency_sec=round(time.perf_counter() - t0, 2),
            detected_language=getattr(info, "language", ""),
            pause_ratio=1.0,
            speech_duration_sec=0.0,
            status="silent",
        )

    if dur_after_vad is not None and 0.0 < float(dur_after_vad) <= duration:
        speech_sec = float(dur_after_vad)
    else:
        speech_sec = _merged_speech_duration(seg_list, duration)

    pause_ratio = round(max(0.0, min(1.0, 1.0 - (speech_sec / duration))), 3) if duration > 0 else 0.0
    latency = round(time.perf_counter() - t0, 2)
    word_count = len(text.split())
    wpm = round((word_count / duration) * 60, 1) if duration > 0 else 0.0
    filler_count = _count_fillers(text)

    return STTResult(
        text=text,
        duration_sec=round(duration, 2),
        wpm=wpm,
        filler_count=filler_count,
        latency_sec=latency,
        detected_language=getattr(info, "language", ""),
        pause_ratio=pause_ratio,
        speech_duration_sec=round(speech_sec, 2),
        status="ok",
    )
