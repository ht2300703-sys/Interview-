import argparse
import glob
import os
import re
import socket
import subprocess
import uuid
from dataclasses import asdict
from typing import Any

import requests
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.agents.analyzer import analyze_cv_jd, generate_dynamic_questions
from src.agents.evaluator import evaluate_interview_structured, format_evaluation_markdown
from src.agents.interviewer import InterviewerAgent, OllamaConnectionError
from src.agents.memory import infer_candidate_level, normalize_candidate_level
from src.audio.post_correction import _apply_phonetic_it_map, correct_asr_text_detailed
from src.audio.stt import _count_fillers, transcribe_audio
from src.audio.tts import text_to_speech
from src.config import (
    BASE_DIR,
    ENABLE_ADAPTIVE_QUESTIONING,
    ENABLE_DYNAMIC_CV_PLANNER,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    PLANNER_PROVIDER,
    TMP_AUDIO_DIR,
    WHISPER_DEVICE,
    WHISPER_MODEL,
)
from src.rag.document_loader import PDFExtractionError, extract_text_from_pdf
from src.rag.retriever import HybridQuestionRetriever, get_role_allowed_topics, is_role_in_bank

DEFAULT_ROLE = "AI Engineer (RAG, LLM, Python, Docker, Redis)"
WEB_DIR = os.path.join(BASE_DIR, "web")
SAMPLE_AUDIO_DIR = os.path.join(BASE_DIR, "data", "test_audio")

app = FastAPI(title="CS311 Voice Multi-Agent Technical Interviewer")
retriever = HybridQuestionRetriever()
_sessions: dict[str, InterviewerAgent] = {}


class TextTurnRequest(BaseModel):
    text: str


class SampleTurnRequest(BaseModel):
    sample_id: str
    language: str | None = "vi"
    use_post_correction: bool = True
    context_keywords: str = ""


class ResetRequest(BaseModel):
    role_topic: str = DEFAULT_ROLE


def _get_or_create_session(session_id: str, role_topic: str = DEFAULT_ROLE) -> InterviewerAgent:
    agent = _sessions.get(session_id)
    if agent is None:
        agent = InterviewerAgent(role_topic=role_topic, retriever=retriever)
        _sessions[session_id] = agent
    return agent


def _list_sample_audios() -> list[dict[str, str]]:
    files = sorted(glob.glob(os.path.join(SAMPLE_AUDIO_DIR, "*.wav")))
    return [{"id": os.path.splitext(os.path.basename(p))[0], "filename": os.path.basename(p)} for p in files]


def _check_ollama_status() -> dict[str, Any]:
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=1.5)
        if r.ok:
            models = [m.get("name", "") for m in r.json().get("models", [])]
            has_model = any(m == OLLAMA_MODEL or m.startswith(f"{OLLAMA_MODEL}:") for m in models)
            return {"online": True, "model": OLLAMA_MODEL, "model_ready": has_model, "models": models}
    except Exception:
        pass
    return {"online": False, "model": OLLAMA_MODEL, "model_ready": False, "models": []}


def _safe_audio_url(wav_path: str | None) -> str | None:
    if not wav_path:
        return None
    return f"/api/audio/{os.path.basename(wav_path)}"


def _serialize_question(q: Any) -> dict[str, Any] | None:
    if q is None:
        return None
    return {
        "id": q.id,
        "topic": q.topic,
        "difficulty": q.difficulty,
        "question": q.question,
        "expected_points": q.expected_points,
        "keywords": q.keywords,
        "score": q.score,
    }


def _last_assistant_question(agent: InterviewerAgent) -> str:
    for msg in reversed(agent.memory.history):
        if msg.get("role") == "assistant":
            return msg.get("content", "")
    return ""


def _cleanup_uploaded_audio(keep: int = 25) -> None:
    files = sorted(glob.glob(os.path.join(TMP_AUDIO_DIR, "upload_*")), key=os.path.getmtime)
    for old_f in files[:-keep]:
        try:
            os.remove(old_f)
        except OSError:
            pass


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "whisper_model": WHISPER_MODEL,
        "whisper_device": WHISPER_DEVICE,
        "question_bank_size": len(retriever.items),
        "dense_available": retriever.dense_available,
        "features": {
            "adaptive_questioning": ENABLE_ADAPTIVE_QUESTIONING,
            "dynamic_cv_planner": ENABLE_DYNAMIC_CV_PLANNER,
            "planner_provider": PLANNER_PROVIDER,
        },
        "ollama": _check_ollama_status(),
        "samples": _list_sample_audios(),
    }


@app.get("/api/audio/{filename}")
def get_audio(filename: str):
    if not re.fullmatch(r"[A-Za-z0-9._-]+\.(?:wav|mp3)", filename):
        raise HTTPException(status_code=400, detail="Tên file audio không hợp lệ.")
    full_path = os.path.abspath(os.path.join(TMP_AUDIO_DIR, filename))
    if not full_path.startswith(os.path.abspath(TMP_AUDIO_DIR)) or not os.path.exists(full_path):
        raise HTTPException(status_code=404, detail="Không tìm thấy file audio.")
    media_type = "audio/mpeg" if filename.endswith(".mp3") else "audio/wav"
    return FileResponse(full_path, media_type=media_type)


@app.post("/api/session/start")
async def start_session(
    role_topic: str = Form(DEFAULT_ROLE),
    jd_text: str = Form(""),
    session_id: str = Form(""),
    cv_file: UploadFile | None = File(None),
    adaptive_questioning: bool | None = Form(None),
    dynamic_cv_planner: bool | None = Form(None),
    planner_provider: str | None = Form(None),
    interview_mode: str = Form("standard"),
    candidate_level: str = Form("auto"),
) -> dict[str, Any]:
    role_clean = (role_topic or "").strip() or DEFAULT_ROLE
    sid = (session_id or "").strip() or uuid.uuid4().hex[:12]

    cv_text = ""
    if cv_file is not None and cv_file.filename:
        tmp_pdf = os.path.join(TMP_AUDIO_DIR, f"cv_{uuid.uuid4().hex[:8]}.pdf")
        try:
            raw_bytes = await cv_file.read()
            with open(tmp_pdf, "wb") as f:
                f.write(raw_bytes)
            cv_text = extract_text_from_pdf(tmp_pdf)
        except PDFExtractionError as exc:
            raise HTTPException(status_code=400, detail=f"Lỗi đọc CV PDF: {exc}") from exc
        finally:
            if os.path.exists(tmp_pdf):
                try:
                    os.remove(tmp_pdf)
                except OSError:
                    pass

    analysis = analyze_cv_jd(cv_text, jd_text or "", fallback_role=role_clean)
    lvl_norm = normalize_candidate_level(candidate_level)
    resolved_level = lvl_norm
    if resolved_level == "auto":
        resolved_level = infer_candidate_level(f"{role_clean} {cv_text[:800]} {analysis.candidate_summary}") or "auto"
    in_bank = is_role_in_bank(role_clean)
    bank_qs = (
        retriever.retrieve(
            analysis.search_query or role_clean,
            top_k=8,
            target_level=resolved_level if resolved_level != "auto" else None,
            allowed_topics=get_role_allowed_topics(role_clean),
        )
        if in_bank
        else []
    )
    dynamic_qs = generate_dynamic_questions(
        analysis,
        cv_text=cv_text,
        jd_text=jd_text or "",
        enabled=dynamic_cv_planner,
        provider=planner_provider,
        role_topic=role_clean,
        candidate_level=resolved_level,
        in_bank=in_bank,
    )
    planned_qs = dynamic_qs + bank_qs

    mode_norm = (interview_mode or "standard").strip().lower()
    agent_kwargs: dict[str, Any] = {
        "role_topic": role_clean,
        "retriever": retriever if in_bank else None,
        "adaptive_questioning": adaptive_questioning,
        "candidate_level": resolved_level,
    }
    if mode_norm == "quick":
        agent_kwargs["min_turns"] = 6
        agent_kwargs["max_turns"] = 10
        agent_kwargs["early_stop_turns"] = 4

    agent = InterviewerAgent(**agent_kwargs)
    agent.reset(
        role_topic=role_clean,
        analysis=analysis,
        planned_questions=planned_qs,
        candidate_level=resolved_level,
    )

    has_cv_projects = bool(getattr(analysis, "projects", None))
    proj_hint = (
        f" Mình thấy trong CV bạn có làm {analysis.projects[0]}."
        if has_cv_projects
        else ""
    )
    intro_ask = (
        "Trước tiên, bạn hãy giới thiệu ngắn gọn về bản thân và dự án thực tế bạn tâm đắc nhất nhé."
        if (has_cv_projects or resolved_level != "intern_fresher")
        else "Trước tiên, bạn hãy giới thiệu ngắn gọn về bản thân, lý do chọn chuyên ngành và mảng kiến thức bạn tự tin nhất nhé."
    )
    greeting = (
        f"Chào bạn, mình sẽ phụ trách buổi phỏng vấn vị trí {role_clean} hôm nay.{proj_hint} "
        "Buổi trao đổi gồm 4 phần gọn: làm quen và kiểm tra nền tảng kỹ thuật, tình huống làm việc nhóm, định hướng công việc và cuối cùng là phần giải đáp câu hỏi từ bạn. "
        f"{intro_ask}"
    )
    agent.add_assistant_message(greeting)
    _sessions[sid] = agent

    tts_path = None
    tts_warn = ""
    try:
        tts_path, _ = text_to_speech(greeting)
    except Exception as exc:
        tts_warn = str(exc)

    active_provider = (planner_provider or PLANNER_PROVIDER or "bank").strip().lower()
    if dynamic_qs and not in_bank:
        rag_mode = f"External/Dynamic Planner ({active_provider}) — {len(dynamic_qs)} câu theo CV/JD"
    elif dynamic_qs:
        rag_mode = f"Hybrid Planner ({active_provider}: {len(dynamic_qs)} câu) + RAG Bank ({len(bank_qs)} câu)"
    elif not in_bank:
        rag_mode = "Free-form LLM (vị trí ngoài kho câu hỏi RAG)"
    else:
        rag_mode = (
            "BM25 + Multilingual Dense (CPU) + RRF + Lightweight Lexical Reranker"
            if retriever.dense_available
            else "BM25-only (offline fallback)"
        )

    return {
        "session_id": sid,
        "role_topic": role_clean,
        "greeting": greeting,
        "audio_url": _safe_audio_url(tts_path),
        "tts_warning": tts_warn,
        "rag_mode": rag_mode,
        "question_bank_size": len(retriever.items),
        "analysis": {
            "candidate_summary": analysis.candidate_summary,
            "skills_matched": analysis.skills_matched,
            "skill_gaps": analysis.skill_gaps,
            "tech_keywords": analysis.tech_keywords,
            "search_query": analysis.search_query,
            "used_fallback": analysis.used_fallback,
            "error_detail": analysis.error_detail,
        },
        "planned_questions": [_serialize_question(q) for q in planned_qs],
        "current_question": _serialize_question(agent.memory.current_question),
    }


def _run_audio_pipeline(
    agent: InterviewerAgent,
    audio_path: str,
    language: str | None,
    use_post_correction: bool,
    context_keywords: str,
) -> dict[str, Any]:
    lang_code = language if language in ("vi", "en") else None
    kw_str = (context_keywords or "").strip()
    if not kw_str and agent.memory.analysis is not None:
        kw_str = ", ".join(agent.memory.analysis.tech_keywords)
    hotwords = kw_str.replace(",", " ") if kw_str else ""

    stt_res = transcribe_audio(audio_path, language=lang_code, hotwords=hotwords)
    if stt_res.status != "ok" or not stt_res.text:
        status_msgs = {
            "empty_file": "File ghi âm trống hoặc không tồn tại. Hãy thử ghi âm lại.",
            "too_short": "Đoạn ghi âm quá ngắn (< 0.25s). Hãy nói đầy đủ câu trả lời.",
            "silent": "Không phát hiện giọng nói trong đoạn ghi âm. Hãy kiểm tra micro và nói rõ hơn.",
            "decode_error": "Không thể giải mã định dạng audio. Hãy thử ghi âm lại hoặc tải file .wav.",
        }
        raise HTTPException(status_code=422, detail=status_msgs.get(stt_res.status, "Không nhận diện được giọng nói."))

    last_q = _last_assistant_question(agent)
    if use_post_correction:
        corr_res = correct_asr_text_detailed(
            stt_res.text,
            context_keywords=kw_str or agent.memory.role_topic,
            last_question=last_q,
        )
        final_text = corr_res.text
        corr_latency = corr_res.latency_sec
        corr_fallback = corr_res.used_fallback
        corr_reason = corr_res.reason
    else:
        final_text = stt_res.text
        corr_latency = 0.0
        corr_fallback = False
        corr_reason = "disabled"

    answered_q = agent.memory.current_question
    answered_is_followup = agent.memory.current_followups > 0
    try:
        reply_text, llm_latency = agent.respond(final_text)
    except OllamaConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    agent.record_turn(
        question=last_q,
        answer_raw=stt_res.text,
        answer_corrected=final_text,
        wpm=stt_res.wpm,
        filler_count=stt_res.filler_count,
        duration_sec=stt_res.duration_sec,
        pause_ratio=stt_res.pause_ratio,
        is_followup=answered_is_followup,
        answered_question=answered_q,
    )

    tts_path = None
    tts_latency = 0.0
    tts_warn = ""
    try:
        tts_path, tts_latency = text_to_speech(reply_text)
    except Exception as exc:
        tts_warn = str(exc)

    total_latency = round(stt_res.latency_sec + corr_latency + llm_latency + tts_latency, 2)
    return {
        "raw_asr": stt_res.text,
        "corrected_asr": final_text,
        "detected_language": stt_res.detected_language,
        "corr_fallback": corr_fallback,
        "corr_reason": corr_reason,
        "reply": reply_text,
        "audio_url": _safe_audio_url(tts_path),
        "tts_warning": tts_warn,
        "speech_metrics": {
            "duration_sec": stt_res.duration_sec,
            "wpm": stt_res.wpm,
            "pause_ratio": stt_res.pause_ratio,
            "filler_count": stt_res.filler_count,
        },
        "latency": {
            "stt": stt_res.latency_sec,
            "post_corr": corr_latency,
            "llm": llm_latency,
            "tts": tts_latency,
            "total": total_latency,
        },
        "turn_count": len(agent.memory.turns),
        "interview_progress": {
            "turn_count": len(agent.memory.turns),
            "min_turns": agent.min_turns,
            "max_turns": agent.max_turns,
            "phase": agent.memory.phase,
            "ladder_depth": agent.memory.ladder_depth,
            "covered_topics": list(agent.memory.covered_topics),
            "topic_scorecard": agent.memory.topic_scorecard_summary(),
            "running_avg_score": agent.memory.running_avg_score(),
            "candidate_tier": agent.memory.candidate_tier(),
            "interview_completed": agent.memory.interview_completed,
            "completion_reason": agent.memory.completion_reason,
        },
        "current_question": _serialize_question(agent.memory.current_question),
        "memory_notes": {
            "strengths": list(agent.memory.notes_strengths),
            "gaps": list(agent.memory.notes_gaps),
        },
    }


@app.post("/api/session/{session_id}/voice")
async def voice_turn(
    session_id: str,
    audio: UploadFile = File(...),
    language: str = Form("vi"),
    use_post_correction: bool = Form(True),
    context_keywords: str = Form(""),
) -> dict[str, Any]:
    agent = _get_or_create_session(session_id)
    ext = os.path.splitext(audio.filename or "")[1].lower()
    if ext not in (".wav", ".webm", ".ogg", ".mp3", ".m4a", ".mp4", ".flac"):
        ext = ".webm"
    tmp_path = os.path.join(TMP_AUDIO_DIR, f"upload_{uuid.uuid4().hex[:8]}{ext}")
    raw_bytes = await audio.read()
    with open(tmp_path, "wb") as f:
        f.write(raw_bytes)
    _cleanup_uploaded_audio(keep=25)
    return _run_audio_pipeline(agent, tmp_path, language, use_post_correction, context_keywords)


@app.post("/api/session/{session_id}/sample")
def sample_turn(session_id: str, req: SampleTurnRequest) -> dict[str, Any]:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", req.sample_id):
        raise HTTPException(status_code=400, detail="Mã file mẫu không hợp lệ.")
    sample_path = os.path.join(SAMPLE_AUDIO_DIR, f"{req.sample_id}.wav")
    if not os.path.exists(sample_path):
        raise HTTPException(status_code=404, detail="Không tìm thấy file audio mẫu.")
    agent = _get_or_create_session(session_id)
    return _run_audio_pipeline(agent, sample_path, req.language, req.use_post_correction, req.context_keywords)


@app.post("/api/session/{session_id}/text")
def text_turn(session_id: str, req: TextTurnRequest) -> dict[str, Any]:
    cleaned = (req.text or "").strip()
    if not cleaned:
        raise HTTPException(status_code=422, detail="Vui lòng nhập nội dung câu trả lời.")
    agent = _get_or_create_session(session_id)
    last_q = _last_assistant_question(agent)
    answered_q = agent.memory.current_question
    answered_is_followup = agent.memory.current_followups > 0

    ctx_terms = agent.memory.role_topic
    if agent.memory.analysis and agent.memory.analysis.tech_keywords:
        ctx_terms += ", " + ", ".join(agent.memory.analysis.tech_keywords)
    normalized = _apply_phonetic_it_map(cleaned, ctx_terms)
    text_fillers = _count_fillers(cleaned)

    try:
        reply_text, llm_latency = agent.respond(normalized)
    except OllamaConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    agent.record_turn(
        question=last_q,
        answer_raw=cleaned,
        answer_corrected=normalized,
        wpm=0.0,
        filler_count=text_fillers,
        duration_sec=0.0,
        pause_ratio=0.0,
        is_followup=answered_is_followup,
        answered_question=answered_q,
    )

    tts_path = None
    tts_latency = 0.0
    tts_warn = ""
    try:
        tts_path, tts_latency = text_to_speech(reply_text)
    except Exception as exc:
        tts_warn = str(exc)

    total_latency = round(llm_latency + tts_latency, 2)
    return {
        "raw_asr": cleaned,
        "corrected_asr": normalized,
        "detected_language": "text",
        "corr_fallback": False,
        "corr_reason": "regex_stage1" if normalized != cleaned else "text_mode",
        "reply": reply_text,
        "audio_url": _safe_audio_url(tts_path),
        "tts_warning": tts_warn,
        "speech_metrics": {
            "duration_sec": 0.0,
            "wpm": 0.0,
            "pause_ratio": 0.0,
            "filler_count": text_fillers,
        },
        "latency": {
            "stt": 0.0,
            "post_corr": 0.0,
            "llm": llm_latency,
            "tts": tts_latency,
            "total": total_latency,
        },
        "turn_count": len(agent.memory.turns),
        "interview_progress": {
            "turn_count": len(agent.memory.turns),
            "min_turns": agent.min_turns,
            "max_turns": agent.max_turns,
            "phase": agent.memory.phase,
            "ladder_depth": agent.memory.ladder_depth,
            "covered_topics": list(agent.memory.covered_topics),
            "topic_scorecard": agent.memory.topic_scorecard_summary(),
            "running_avg_score": agent.memory.running_avg_score(),
            "candidate_tier": agent.memory.candidate_tier(),
            "interview_completed": agent.memory.interview_completed,
            "completion_reason": agent.memory.completion_reason,
        },
        "current_question": _serialize_question(agent.memory.current_question),
        "memory_notes": {
            "strengths": list(agent.memory.notes_strengths),
            "gaps": list(agent.memory.notes_gaps),
        },
    }


@app.post("/api/session/{session_id}/evaluate")
def evaluate_session(session_id: str) -> dict[str, Any]:
    agent = _sessions.get(session_id)
    if agent is None or not agent.memory.turns:
        raise HTTPException(status_code=400, detail="Chưa có lượt trả lời nào để chấm điểm Rubric.")
    res = evaluate_interview_structured(agent.memory, temperature=0.0)
    md = format_evaluation_markdown(res, agent.memory.role_topic)
    return {
        "role_topic": agent.memory.role_topic,
        "overall_score": res.overall_score,
        "criteria": [
            asdict(res.technical_accuracy),
            asdict(res.technical_depth),
            asdict(res.problem_solving),
            asdict(res.communication_voice),
        ],
        "strengths": res.strengths,
        "improvements": res.improvements,
        "recommendations": res.recommendations,
        "question_reviews": [asdict(r) for r in res.question_reviews],
        "speech_summary": {
            "turn_count": res.turn_count,
            "total_duration_sec": res.total_duration_sec,
            "avg_wpm": res.avg_wpm,
            "avg_pause_ratio": res.avg_pause_ratio,
            "total_fillers": res.total_fillers,
        },
        "latency_sec": res.latency_sec,
        "used_fallback": res.used_fallback,
        "markdown": md,
    }


@app.post("/api/session/{session_id}/reset")
def reset_session(session_id: str, req: ResetRequest) -> dict[str, Any]:
    role_clean = (req.role_topic or "").strip() or DEFAULT_ROLE
    _sessions[session_id] = InterviewerAgent(role_topic=role_clean, retriever=retriever)
    return {"status": "reset", "session_id": session_id, "role_topic": role_clean}


if os.path.isdir(WEB_DIR):
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/")
def serve_index():
    index_path = os.path.join(WEB_DIR, "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="Không tìm thấy web/index.html.")
    return FileResponse(index_path)


def _get_lan_ip() -> str:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def _ensure_self_signed_cert(cert_dir: str, lan_ip: str) -> tuple[str, str]:
    os.makedirs(cert_dir, exist_ok=True)
    cert_path = os.path.join(cert_dir, "lan_cert.pem")
    key_path = os.path.join(cert_dir, "lan_key.pem")
    ip_marker = os.path.join(cert_dir, "lan_ip.txt")

    prev_ip = ""
    if os.path.exists(ip_marker):
        with open(ip_marker, "r", encoding="utf-8") as f:
            prev_ip = f.read().strip()

    if os.path.exists(cert_path) and os.path.exists(key_path) and prev_ip == lan_ip:
        return cert_path, key_path

    san = f"subjectAltName=DNS:localhost,IP:127.0.0.1,IP:{lan_ip}"
    subprocess.run(
        [
            "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
            "-keyout", key_path,
            "-out", cert_path,
            "-days", "30",
            "-subj", f"/CN={lan_ip}",
            "-addext", san,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    with open(ip_marker, "w", encoding="utf-8") as f:
        f.write(lan_ip)
    return cert_path, key_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy giao diện Dark Studio FastAPI cho CS311 Voice Interviewer.")
    parser.add_argument("--host", default="127.0.0.1", help="Host lắng nghe (mặc định 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Cổng lắng nghe (mặc định 8000)")
    parser.add_argument("--lan", action="store_true", help="Mở mạng LAN với HTTPS tự ký để dùng micro từ điện thoại")
    parser.add_argument("--no-ssl", action="store_true", help="Tắt HTTPS khi chạy --lan (chỉ dùng text/upload)")
    args = parser.parse_args()

    if args.lan:
        lan_ip = _get_lan_ip()
        if args.no_ssl:
            print(f"Dark Studio Web UI (HTTP LAN): http://{lan_ip}:{args.port}")
            uvicorn.run(app, host="0.0.0.0", port=args.port)
            return
        cert_dir = os.path.join(TMP_AUDIO_DIR, "certs")
        cert_path, key_path = _ensure_self_signed_cert(cert_dir, lan_ip)
        print(f"Dark Studio Web UI (HTTPS LAN cho điện thoại): https://{lan_ip}:{args.port}")
        print("Lưu ý: trên điện thoại chọn 'Nâng cao' -> 'Tiếp tục truy cập' để cấp quyền Micro.")
        uvicorn.run(app, host="0.0.0.0", port=args.port, ssl_certfile=cert_path, ssl_keyfile=key_path)
        return

    print(f"Dark Studio Web UI: http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
