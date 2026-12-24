import glob
import os
from typing import Any
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
import gradio as gr

from src.agents.analyzer import analyze_cv_jd, build_session_greeting
from src.agents.evaluator import evaluate_interview
from src.agents.interviewer import InterviewerAgent, OllamaConnectionError
from src.audio.post_correction import correct_asr_text_detailed
from src.audio.stt import transcribe_audio
from src.audio.tts import text_to_speech
from src.config import BASE_DIR
from src.rag.document_loader import PDFExtractionError, extract_text_from_pdf
from src.rag.retriever import HybridQuestionRetriever

DEFAULT_ROLE = "AI Engineer (RAG, LLM, Python, Docker, Redis)"
retriever = HybridQuestionRetriever()
SAMPLE_AUDIO_FILES = sorted(glob.glob(os.path.join(BASE_DIR, "data", "test_audio", "*.wav")))

LANG_MAP = {
    "Tự động (Việt + Anh)": None,
    "Tiếng Việt (pha thuật ngữ Anh)": "vi",
    "Tiếng Anh (English)": "en",
}

AUDIO_STATUS_MESSAGES = {
    "model_error": "Không nạp được Whisper cục bộ. Kiểm tra model hoặc nhập văn bản.",
    "empty_file": "⚠️ File ghi âm trống hoặc không tồn tại. Hãy ghi âm lại và bấm **Stop** trước khi gửi.",
    "too_short": "⚠️ Đoạn ghi âm quá ngắn (< 0.25s). Hãy nói đầy đủ câu trả lời rồi bấm **Stop**.",
    "silent": "⚠️ Không phát hiện giọng nói (audio im lặng hoặc chỉ có nhiễu nền). Hãy kiểm tra micro và nói rõ hơn.",
    "decode_error": "⚠️ Không thể giải mã file audio. Hãy thử ghi âm lại hoặc dùng file `.wav` hợp lệ.",
}


def _extract_message_text(content: Any) -> str:
    """Trích xuất chuỗi văn bản an toàn từ format message của Gradio 6 gr.Chatbot (str | list[dict] | dict)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type", "text") == "text":
                parts.append(str(item.get("text", "")))
        return " ".join(p for p in parts if p).strip()
    if isinstance(content, dict):
        return str(content.get("text", content.get("content", ""))).strip()
    return str(content or "").strip()


def _normalize_chat_history(chat_history: list | None) -> list[dict[str, str]]:
    normalized = []
    for msg in (chat_history or []):
        if isinstance(msg, dict) and "role" in msg:
            normalized.append({"role": str(msg["role"]), "content": _extract_message_text(msg.get("content", ""))})
    return normalized


def start_interview(
    role_topic: str,
    cv_file: str | None,
    jd_text: str,
    chat_history: list | None,
    agent_state: InterviewerAgent | None,
):
    role_clean = (role_topic or "").strip() or DEFAULT_ROLE
    prev_history = _normalize_chat_history(chat_history)
    agent = agent_state if isinstance(agent_state, InterviewerAgent) else InterviewerAgent(role_topic=role_clean)

    try:
        cv_text = extract_text_from_pdf(cv_file) if cv_file else ""
    except PDFExtractionError as pdf_err:
        err_msg = f"❌ Lỗi đọc CV PDF: {pdf_err}"
        return prev_history, None, None, err_msg, role_clean, err_msg, "", agent

    try:
        analysis = analyze_cv_jd(cv_text, jd_text or "", fallback_role=role_clean)
        planned_qs = retriever.retrieve(analysis.search_query or role_clean, top_k=8)

        new_agent = InterviewerAgent(role_topic=role_clean)
        new_agent.reset(role_topic=role_clean, analysis=analysis, planned_questions=planned_qs)

        keywords_str = ", ".join(analysis.tech_keywords)
        q_list_md = "\n".join(
            f"{i}. **[{q.topic} | {q.difficulty} | Score={q.score}]** {q.question}"
            for i, q in enumerate(planned_qs[:5], 1)
        )
        fallback_banner = (
            f"\n> ⚠️ **Cảnh báo:** CV-JD Analyzer dùng chế độ dự phòng ({analysis.error_detail}). "
            "Hãy kiểm tra `ollama serve` và model `qwen2.5:3b`.\n"
            if analysis.used_fallback
            else ""
        )
        rag_mode = (
            "BM25 + Multilingual Dense (CPU) + RRF + Lightweight Lexical Reranker"
            if retriever.dense_available
            else "BM25 + xếp lại (thiếu Dense)"
        )
        analysis_md = (
            f"### Kết quả CV-JD Analyzer Agent{fallback_banner}\n"
            f"- **Tóm tắt:** {analysis.candidate_summary}\n"
            f"- **Skill Gaps cần hỏi sâu:** {', '.join(analysis.skill_gaps) or 'Chưa xác định'}\n"
            f"- **Tech Keywords (tự động nạp vào Whisper Hotwords & Post-Correction):** `{keywords_str}`\n\n"
            f"### Top câu hỏi truy xuất từ RAG 2.0 ({rag_mode} — đã nạp {len(planned_qs)}/{len(retriever.items)} câu)\n"
            f"{q_list_md}"
        )

        greeting = build_session_greeting(role_clean, analysis)
        new_agent.adaptive_questioning = bool(analysis.cv_highlights()) or new_agent.adaptive_questioning
        new_agent.add_assistant_message(greeting)

        tts_path = None
        status_msg = "✅ Đã phân tích CV/JD, truy xuất RAG 2.0 và bắt đầu phiên phỏng vấn!"
        if analysis.used_fallback:
            status_msg = "⚠️ Đã bắt đầu phiên phỏng vấn ở chế độ phân tích dự phòng (kiểm tra `ollama serve`)."
        try:
            tts_path, _ = text_to_speech(greeting)
        except Exception as tts_err:
            status_msg += f"\n\n⚠️ **Cảnh báo TTS:** Không phát được giọng nói ({tts_err}). Bạn vẫn có thể đọc câu hỏi ở khung chat."

        return (
            [{"role": "assistant", "content": greeting}],
            tts_path,
            None,
            analysis_md,
            keywords_str,
            status_msg,
            "",
            new_agent,
        )
    except Exception as e:
        err_msg = f"❌ Lỗi khởi tạo phiên phỏng vấn: `{type(e).__name__}: {e}`"
        return prev_history, None, None, err_msg, role_clean, err_msg, "", agent


def reset_interview(role_topic: str, agent_state: InterviewerAgent | None):
    role_clean = (role_topic or "").strip() or DEFAULT_ROLE
    fresh_agent = InterviewerAgent(role_topic=role_clean)
    return (
        [],
        None,
        None,
        "",
        role_clean,
        "🔄 Đã làm mới phiên phỏng vấn. Hãy bấm **Phân tích CV/JD & Bắt đầu phỏng vấn** để bắt đầu.",
        "",
        fresh_agent,
    )


def process_voice_turn(
    audio_path: str | None,
    chat_history: list | None,
    lang_choice: str,
    use_post_correction: bool,
    context_keywords: str,
    role_topic: str,
    agent_state: InterviewerAgent | None,
):
    history = _normalize_chat_history(chat_history)
    role_clean = (role_topic or "").strip() or DEFAULT_ROLE
    agent = agent_state if isinstance(agent_state, InterviewerAgent) else InterviewerAgent(role_topic=role_clean)

    if agent.memory.interview_completed:
        return history, None, None, "Phiên đã kết thúc. Hãy chấm điểm hoặc tạo phiên mới.", agent
    if not audio_path:
        return (
            history,
            None,
            None,
            "⚠️ Chưa có file ghi âm. Hãy bấm ghi âm, nói xong bấm **Stop**, hoặc dùng khung nhập văn bản dự phòng bên dưới.",
            agent,
        )

    try:
        lang_code = LANG_MAP.get(lang_choice, None)
        hotwords = context_keywords.replace(",", " ") if context_keywords else ""
        stt_res = transcribe_audio(audio_path, language=lang_code, hotwords=hotwords)

        if stt_res.status != "ok" or not stt_res.text:
            msg = AUDIO_STATUS_MESSAGES.get(
                stt_res.status,
                "⚠️ Không nhận diện được giọng nói, hãy thử nói to và rõ hơn.",
            )
            return history, None, None, msg, agent

        last_q = ""
        if history and history[-1].get("role") == "assistant":
            last_q = _extract_message_text(history[-1].get("content", ""))

        corr_warn = ""
        if use_post_correction:
            corr_res = correct_asr_text_detailed(
                stt_res.text,
                context_keywords=context_keywords or agent.memory.role_topic,
                last_question=last_q,
            )
            final_text, corr_latency = corr_res.text, corr_res.latency_sec
            if corr_res.used_fallback:
                corr_warn = f"\n> ⚠️ **Post-Correction guard (`{corr_res.reason}`):** giữ bản an toàn không bị viết lại.\n"
        else:
            final_text, corr_latency = stt_res.text, 0.0

        # Lưu snapshot câu hỏi ĐANG trả lời TRƯỚC khi agent.respond() chuyển sang câu hỏi kế tiếp
        answered_q = agent.memory.current_question
        answered_is_followup = agent.memory.current_followups > 0

        # Atomic turn ordering: gọi agent.respond() TRƯỚC khi record_turn để lỗi Ollama không làm hỏng memory
        reply_text, llm_latency = agent.respond(final_text)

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

        tts_audio_path = None
        tts_latency = 0.0
        tts_warn = ""
        try:
            tts_audio_path, tts_latency = text_to_speech(reply_text)
        except Exception as tts_err:
            tts_warn = f"\n> ⚠️ **Cảnh báo TTS:** Không tổng hợp được giọng nói ({tts_err}).\n"

        total_latency = round(stt_res.latency_sec + corr_latency + llm_latency + tts_latency, 2)
        asr_diff = (
            f"**Raw ASR ({stt_res.detected_language}):** `{stt_res.text}`\n\n"
            f"**Post-Corrected ASR:** `{final_text}`\n\n"
            if use_post_correction and final_text != stt_res.text
            else f"**ASR ({stt_res.detected_language}):** `{final_text}`\n\n"
        )
        metrics_md = (
            f"{asr_diff}{corr_warn}{tts_warn}"
            f"**Speech Metrics:** Thời lượng `{stt_res.duration_sec}s` | "
            f"Tốc độ `{stt_res.wpm} WPM` | Khoảng lặng `{stt_res.pause_ratio * 100:.1f}%` | "
            f"Từ đệm `{stt_res.filler_count}`\n\n"
            f"**Latency:** STT `{stt_res.latency_sec}s` + Post-Corr `{corr_latency}s` + "
            f"LLM `{llm_latency}s` + TTS `{tts_latency}s` = **Tổng `{total_latency}s`**"
        )

        updated_history = history + [
            {"role": "user", "content": final_text},
            {"role": "assistant", "content": reply_text},
        ]
        return updated_history, tts_audio_path, None, metrics_md, agent

    except OllamaConnectionError as ollama_err:
        return history, None, audio_path, f"❌ {ollama_err}", agent
    except Exception as e:
        return history, None, audio_path, f"❌ Lỗi xử lý: `{type(e).__name__}: {e}`", agent


def process_text_turn(
    text_answer: str,
    chat_history: list | None,
    role_topic: str,
    agent_state: InterviewerAgent | None,
):
    """Chế độ nhập văn bản dự phòng khi micro lỗi hoặc demo không có mic."""
    history = _normalize_chat_history(chat_history)
    role_clean = (role_topic or "").strip() or DEFAULT_ROLE
    agent = agent_state if isinstance(agent_state, InterviewerAgent) else InterviewerAgent(role_topic=role_clean)

    if agent.memory.interview_completed:
        return history, None, "", "Phiên đã kết thúc. Hãy chấm điểm hoặc tạo phiên mới.", agent
    cleaned = (text_answer or "").strip()
    if not cleaned:
        return history, None, "", "⚠️ Hãy nhập nội dung câu trả lời trước khi gửi.", agent

    try:
        last_q = ""
        if history and history[-1].get("role") == "assistant":
            last_q = _extract_message_text(history[-1].get("content", ""))

        answered_q = agent.memory.current_question
        answered_is_followup = agent.memory.current_followups > 0
        reply_text, llm_latency = agent.respond(cleaned)

        agent.record_turn(
            question=last_q,
            answer_raw=cleaned,
            answer_corrected=cleaned,
            wpm=0.0,
            filler_count=0,
            duration_sec=0.0,
            pause_ratio=0.0,
            is_followup=answered_is_followup,
            answered_question=answered_q,
        )

        tts_audio_path = None
        tts_latency = 0.0
        tts_warn = ""
        try:
            tts_audio_path, tts_latency = text_to_speech(reply_text)
        except Exception as tts_err:
            tts_warn = f"\n> ⚠️ **Cảnh báo TTS:** Không tổng hợp được giọng nói ({tts_err}).\n"

        total_latency = round(llm_latency + tts_latency, 2)
        metrics_md = (
            f"**Chế độ văn bản dự phòng:** `{cleaned}`\n\n{tts_warn}"
            f"**Latency:** LLM `{llm_latency}s` + TTS `{tts_latency}s` = **Tổng `{total_latency}s`**"
        )
        updated_history = history + [
            {"role": "user", "content": cleaned},
            {"role": "assistant", "content": reply_text},
        ]
        return updated_history, tts_audio_path, "", metrics_md, agent

    except OllamaConnectionError as ollama_err:
        return history, None, text_answer, f"❌ {ollama_err}", agent
    except Exception as e:
        return history, None, text_answer, f"❌ Lỗi xử lý: `{type(e).__name__}: {e}`", agent


def finish_and_evaluate(agent_state: InterviewerAgent | None) -> str:
    if not isinstance(agent_state, InterviewerAgent):
        return "⚠️ Chưa có phiên phỏng vấn nào đang hoạt động."
    try:
        report, _ = evaluate_interview(agent_state.memory)
        return report
    except Exception as e:
        return f"❌ Lỗi chấm điểm: `{type(e).__name__}: {e}`"


with gr.Blocks(title="CS311 Voice Multi-Agent Technical Interviewer (CS311 local)") as demo:
    gr.Markdown("# Voice-Enabled Multi-Agent Technical Interviewer (CS311 UIT)")

    agent_state = gr.State(value=lambda: InterviewerAgent(role_topic=DEFAULT_ROLE))
    keywords_state = gr.State(value=DEFAULT_ROLE)

    with gr.Accordion("1. Thiết lập CV / JD & Phân tích RAG 2.0", open=True):
        with gr.Row():
            role_input = gr.Textbox(
                label="Vị trí phỏng vấn",
                value=DEFAULT_ROLE,
                scale=2,
            )
            cv_upload = gr.File(
                label="Upload CV (PDF — tùy chọn)",
                file_types=[".pdf"],
                type="filepath",
                scale=1,
            )
        jd_input = gr.Textbox(
            label="Dán mô tả công việc JD (tùy chọn)",
            placeholder="Ví dụ: Yêu cầu kinh nghiệm Python, xây dựng hệ thống RAG, tối ưu latency LLM, Docker...",
            lines=2,
        )
        with gr.Row():
            start_btn = gr.Button("Phân tích CV/JD & Bắt đầu phỏng vấn", variant="primary", scale=3)
            reset_btn = gr.Button("Phiên mới / Reset", variant="secondary", scale=1)
        analysis_box = gr.Markdown("")

    gr.Markdown("### 2. Phỏng vấn bằng Giọng nói (Faster-Whisper + Ollama + TTS cục bộ)")
    with gr.Row():
        lang_radio = gr.Radio(
            choices=list(LANG_MAP.keys()),
            value="Tiếng Việt (pha thuật ngữ Anh)",
            label="Chế độ ngôn ngữ ASR",
            scale=2,
        )
        post_corr_chk = gr.Checkbox(
            value=True,
            label="Bật Context-Aware ASR Post-Correction (Phonetic Map + LLM Guard)",
            scale=1,
        )

    chatbot = gr.Chatbot(label="Lịch sử phỏng vấn", height=320)
    with gr.Row():
        mic_input = gr.Audio(
            sources=["microphone", "upload"],
            type="filepath",
            label="Ghi âm hoặc Upload file audio câu trả lời (Stop tự động gửi)",
        )
        ai_audio = gr.Audio(label="Giọng nói AI Interviewer", autoplay=True)

    with gr.Row():
        submit_btn = gr.Button("Gửi file audio đã upload / ghi âm", variant="primary", scale=2)
        eval_btn = gr.Button("Kết thúc & Chấm điểm Rubric", variant="secondary", scale=1)

    with gr.Accordion("Phương án dự phòng khi mic lỗi (Nhập văn bản hoặc chọn audio mẫu)", open=False):
        with gr.Row():
            text_fallback_input = gr.Textbox(
                label="Nhập câu trả lời bằng văn bản",
                placeholder="Ví dụ: Em dùng Hybrid Search kết hợp BM25 và Dense Vector với RRF để tăng Recall...",
                scale=4,
            )
            text_submit_btn = gr.Button("Gửi văn bản", variant="secondary", scale=1)
        if SAMPLE_AUDIO_FILES:
            gr.Examples(
                examples=[[p] for p in SAMPLE_AUDIO_FILES[:3]],
                inputs=[mic_input],
                label="Hoặc bấm chọn 1 file audio mẫu có sẵn rồi bấm 'Gửi file audio đã upload / ghi âm'",
            )

    metrics_box = gr.Markdown("Sẵn sàng đo Speech Metrics, ASR Post-Correction & Latency...")
    report_box = gr.Markdown("")

    start_btn.click(
        start_interview,
        inputs=[role_input, cv_upload, jd_input, chatbot, agent_state],
        outputs=[chatbot, ai_audio, mic_input, analysis_box, keywords_state, metrics_box, report_box, agent_state],
    )
    reset_btn.click(
        reset_interview,
        inputs=[role_input, agent_state],
        outputs=[chatbot, ai_audio, mic_input, analysis_box, keywords_state, metrics_box, report_box, agent_state],
    )
    mic_input.stop_recording(
        process_voice_turn,
        inputs=[mic_input, chatbot, lang_radio, post_corr_chk, keywords_state, role_input, agent_state],
        outputs=[chatbot, ai_audio, mic_input, metrics_box, agent_state],
    )
    submit_btn.click(
        process_voice_turn,
        inputs=[mic_input, chatbot, lang_radio, post_corr_chk, keywords_state, role_input, agent_state],
        outputs=[chatbot, ai_audio, mic_input, metrics_box, agent_state],
    )
    text_submit_btn.click(
        process_text_turn,
        inputs=[text_fallback_input, chatbot, role_input, agent_state],
        outputs=[chatbot, ai_audio, text_fallback_input, metrics_box, agent_state],
    )
    text_fallback_input.submit(
        process_text_turn,
        inputs=[text_fallback_input, chatbot, role_input, agent_state],
        outputs=[chatbot, ai_audio, text_fallback_input, metrics_box, agent_state],
    )
    eval_btn.click(finish_and_evaluate, inputs=[agent_state], outputs=[report_box])


if __name__ == "__main__":
    demo.launch()
