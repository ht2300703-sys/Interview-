(() => {
  const state = {
    sessionId: null,
    active: false,
    busy: false,
    turnCount: 0,
    contextKeywords: "",
    analysis: null,
    plannedQuestions: [],
    ragMode: "Hybrid RRF",
    questionBankSize: 80,
    memoryNotes: { strengths: [], gaps: [] },
    lastRubricMarkdown: "",
    // Recording handles
    recording: false,
    mediaRecorder: null,
    mediaStream: null,
    audioChunks: [],
    audioCtx: null,
    analyser: null,
    rafId: null,
    timerId: null,
    recStartMs: 0,
  };

  const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const $ = (id) => document.getElementById(id);

  const els = {
    ollamaPill: $("ollama-pill"),
    ollamaStatusText: $("ollama-status-text"),
    turnPill: $("turn-pill"),
    toggleSetupBtn: $("toggle-setup-btn"),
    setupPanel: $("setup-panel"),
    ragBankMeta: $("rag-bank-meta"),
    startForm: $("start-form"),
    roleInput: $("role-input"),
    levelSelect: $("level-select"),
    cvFile: $("cv-file"),
    jdInput: $("jd-input"),
    startBtn: $("start-btn"),
    setupError: $("setup-error"),
    evaluateBtn: $("evaluate-btn"),
    resetBtn: $("reset-btn"),
    topicStrip: $("topic-strip"),
    activeTopicBadge: $("active-topic-badge"),
    activeDiffBadge: $("active-diff-badge"),
    activeQuestionHint: $("active-question-hint"),
    transcriptList: $("transcript-list"),
    emptyState: $("empty-state"),
    consoleAlert: $("console-alert"),
    recordBtn: $("record-btn"),
    recStateLabel: $("rec-state-label"),
    recTimer: $("rec-timer"),
    waveformCanvas: $("waveform-canvas"),
    aiAudioPlayer: $("ai-audio-player"),
    langSelect: $("lang-select"),
    postCorrToggle: $("post-corr-toggle"),
    handsfreeToggle: $("handsfree-toggle"),
    audioUploadLabel: $("audio-upload-label"),
    audioUploadInput: $("audio-upload-input"),
    sampleSelect: $("sample-select"),
    runSampleBtn: $("run-sample-btn"),
    textForm: $("text-form"),
    textInput: $("text-input"),
    textSendBtn: $("text-send-btn"),
    asrLangBadge: $("asr-lang-badge"),
    asrDiffBody: $("asr-diff-body"),
    speechDurationBadge: $("speech-duration-badge"),
    metricWpm: $("metric-wpm"),
    metricPause: $("metric-pause"),
    metricFillers: $("metric-fillers"),
    latencyTotal: $("latency-total"),
    barStt: $("bar-stt"),
    barCorr: $("bar-corr"),
    barLlm: $("bar-llm"),
    barTts: $("bar-tts"),
    latStt: $("lat-stt"),
    latCorr: $("lat-corr"),
    latLlm: $("lat-llm"),
    latTts: $("lat-tts"),
    ragModeBadge: $("rag-mode-badge"),
    ragContextBody: $("rag-context-body"),
    rubricDialog: $("rubric-dialog"),
    rubricMeta: $("rubric-meta"),
    rubricBody: $("rubric-body"),
    copyRubricBtn: $("copy-rubric-btn"),
    closeRubricBtn: $("close-rubric-btn"),
    resetDialog: $("reset-dialog"),
    cancelResetBtn: $("cancel-reset-btn"),
    confirmResetBtn: $("confirm-reset-btn"),
  };

  function escapeHtml(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function formatDuration(ms) {
    const totalSec = Math.max(0, Math.floor(ms / 1000));
    const m = String(Math.floor(totalSec / 60)).padStart(2, "0");
    const s = String(totalSec % 60).padStart(2, "0");
    return `${m}:${s}`;
  }

  function showConsoleAlert(message, isError = false) {
    if (!message) {
      els.consoleAlert.hidden = true;
      els.consoleAlert.textContent = "";
      els.consoleAlert.classList.remove("is-error");
      return;
    }
    els.consoleAlert.hidden = false;
    els.consoleAlert.textContent = message;
    els.consoleAlert.classList.toggle("is-error", isError);
  }

  function setSetupError(message) {
    if (!message) {
      els.setupError.hidden = true;
      els.setupError.textContent = "";
      return;
    }
    els.setupError.hidden = false;
    els.setupError.textContent = message;
  }

  function syncControls() {
    const canInteract = state.active && !state.busy;
    els.recordBtn.disabled = !state.active || (state.busy && !state.recording);
    els.textInput.disabled = !canInteract || state.recording;
    els.textSendBtn.disabled = !canInteract || state.recording;
    els.audioUploadInput.disabled = !canInteract || state.recording;
    els.audioUploadLabel.classList.toggle("is-disabled", !canInteract || state.recording);
    els.audioUploadLabel.setAttribute("aria-disabled", String(!canInteract || state.recording));
    els.runSampleBtn.disabled = !canInteract || state.recording || !els.sampleSelect.value;
    els.evaluateBtn.disabled = !state.active || state.busy || state.turnCount === 0;
    els.startBtn.disabled = state.busy || state.recording;
    els.turnPill.textContent = `${state.turnCount} lượt`;
  }

  function setBusy(busy, statusText = "") {
    state.busy = busy;
    if (statusText) {
      els.recStateLabel.textContent = statusText;
      els.recStateLabel.classList.remove("is-recording");
    } else if (state.active && !state.recording) {
      els.recStateLabel.textContent = "Nhấn micro để trả lời (hoặc tải file / gõ bên dưới)";
      els.recStateLabel.classList.remove("is-recording");
    }
    syncControls();
  }

  // Idle flat oscilloscope baseline on canvas
  function drawIdleWaveform() {
    const canvas = els.waveformCanvas;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.strokeStyle = "#2b3544";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();
  }

  function startWaveformLoop() {
    if (!state.analyser || prefersReducedMotion) {
      drawIdleWaveform();
      return;
    }
    const canvas = els.waveformCanvas;
    const ctx = canvas.getContext("2d");
    const bufferLen = state.analyser.frequencyBinCount;
    const dataArray = new Uint8Array(bufferLen);

    const draw = () => {
      if (!state.recording) {
        drawIdleWaveform();
        return;
      }
      state.rafId = requestAnimationFrame(draw);
      state.analyser.getByteTimeDomainData(dataArray);
      const w = canvas.width;
      const h = canvas.height;
      ctx.clearRect(0, 0, w, h);

      ctx.strokeStyle = "#3b82f6";
      ctx.lineWidth = 2;
      ctx.beginPath();
      const sliceWidth = w / bufferLen;
      let x = 0;
      for (let i = 0; i < bufferLen; i += 1) {
        const v = dataArray[i] / 128.0;
        const y = (v * h) / 2;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
        x += sliceWidth;
      }
      ctx.lineTo(w, h / 2);
      ctx.stroke();
    };
    draw();
  }

  function stopWaveform() {
    if (state.rafId) {
      cancelAnimationFrame(state.rafId);
      state.rafId = null;
    }
    if (state.audioCtx) {
      state.audioCtx.close().catch(() => {});
      state.audioCtx = null;
      state.analyser = null;
    }
    drawIdleWaveform();
  }

  function playAiAudio(url, autoPlay = true) {
    if (!url) return;
    els.aiAudioPlayer.src = url;
    if (autoPlay && !prefersReducedMotion) {
      els.aiAudioPlayer.play().catch(() => {
        // Mobile Safari/Chrome may block autoplay without direct gesture; controls remain visible
      });
    }
  }

  function appendMessage(role, content, audioUrl = null) {
    if (els.emptyState) {
      els.emptyState.hidden = true;
    }
    const wrapper = document.createElement("article");
    wrapper.className = `msg ${role === "user" ? "msg-user" : "msg-assistant"}`;

    const header = document.createElement("div");
    header.className = "msg-header";

    const roleEl = document.createElement("span");
    roleEl.className = "msg-role";
    roleEl.textContent = role === "user" ? "Ứng viên" : "AI Interviewer";
    header.appendChild(roleEl);

    if (role === "assistant" && audioUrl) {
      const replayBtn = document.createElement("button");
      replayBtn.type = "button";
      replayBtn.className = "msg-replay";
      replayBtn.textContent = "Nghe lại";
      replayBtn.addEventListener("click", () => playAiAudio(audioUrl, true));
      header.appendChild(replayBtn);
    }

    const body = document.createElement("p");
    body.className = "msg-body";
    body.textContent = content;

    wrapper.appendChild(header);
    wrapper.appendChild(body);
    els.transcriptList.appendChild(wrapper);

    const scroller = els.transcriptList.parentElement;
    if (scroller) {
      scroller.scrollTop = scroller.scrollHeight;
    }
  }

  function updateTopicStrip(currentQuestion) {
    els.topicStrip.hidden = false;
    if (!currentQuestion) {
      els.activeTopicBadge.textContent = "Khởi động";
      els.activeDiffBadge.textContent = "Giới thiệu";
      els.activeQuestionHint.textContent = "Giới thiệu bản thân và dự án kỹ thuật tâm đắc nhất.";
      return;
    }
    els.activeTopicBadge.textContent = currentQuestion.topic;
    els.activeDiffBadge.textContent = currentQuestion.difficulty;
    els.activeQuestionHint.textContent = currentQuestion.question;
  }

  // Word-level diff highlight between Raw ASR and Post-Corrected ASR
  function renderAsrDiff(data) {
    const langLabel = data.detected_language === "text" ? "Văn bản" : (data.detected_language || "vi").toUpperCase();
    els.asrLangBadge.textContent = langLabel;

    const raw = data.raw_asr || "";
    const corr = data.corrected_asr || "";

    if (raw === corr) {
      const guardHtml = data.corr_fallback
        ? `<p class="guard-note">Post-Correction guard (${escapeHtml(data.corr_reason)}): giữ bản an toàn không bị viết lại.</p>`
        : "";
      els.asrDiffBody.innerHTML = `
        <div class="asr-box">
          <span class="asr-box-label">Bản nhận dạng (không cần chỉnh sửa thêm)</span>
          ${escapeHtml(corr)}
        </div>
        ${guardHtml}
      `;
      return;
    }

    const rawWords = raw.split(/\s+/);
    const corrWords = corr.split(/\s+/);
    const rawSet = new Set(rawWords.map((w) => w.toLowerCase()));
    const corrSet = new Set(corrWords.map((w) => w.toLowerCase()));

    const rawHtml = rawWords
      .map((w) => (corrSet.has(w.toLowerCase()) ? escapeHtml(w) : `<span class="diff-removed">${escapeHtml(w)}</span>`))
      .join(" ");
    const corrHtml = corrWords
      .map((w) => (rawSet.has(w.toLowerCase()) ? escapeHtml(w) : `<span class="diff-added">${escapeHtml(w)}</span>`))
      .join(" ");

    const guardHtml = data.corr_fallback
      ? `<p class="guard-note">Đã dùng Phonetic Map (LLM guard: ${escapeHtml(data.corr_reason)}).</p>`
      : "";

    els.asrDiffBody.innerHTML = `
      <div class="asr-box">
        <span class="asr-box-label">Raw ASR</span>
        ${rawHtml}
      </div>
      <div class="asr-box">
        <span class="asr-box-label">Post-Corrected ASR</span>
        ${corrHtml}
      </div>
      ${guardHtml}
    `;
  }

  function renderSpeechMetrics(m) {
    els.speechDurationBadge.textContent = `${Number(m.duration_sec || 0).toFixed(1)}s`;

    const wpm = Number(m.wpm || 0);
    els.metricWpm.textContent = wpm > 0 ? `${Math.round(wpm)} WPM` : "—";
    els.metricWpm.className = "metric-value tabular-nums";
    if (wpm > 0) {
      els.metricWpm.classList.add(wpm >= 100 && wpm <= 165 ? "is-good" : "is-warn");
    }

    const pausePct = Math.round(Number(m.pause_ratio || 0) * 100);
    els.metricPause.textContent = m.duration_sec > 0 ? `${pausePct}%` : "—";
    els.metricPause.className = "metric-value tabular-nums";
    if (m.duration_sec > 0) {
      els.metricPause.classList.add(pausePct <= 30 ? "is-good" : "is-warn");
    }

    const fillers = Number(m.filler_count || 0);
    els.metricFillers.textContent = m.duration_sec > 0 ? String(fillers) : "—";
    els.metricFillers.className = "metric-value tabular-nums";
    if (m.duration_sec > 0) {
      els.metricFillers.classList.add(fillers <= 2 ? "is-good" : "is-warn");
    }
  }

  function renderLatency(lat) {
    const total = Math.max(Number(lat.total || 0), 0.01);
    els.latencyTotal.textContent = `${Number(lat.total || 0).toFixed(2)}s`;
    els.latStt.textContent = `${Number(lat.stt || 0).toFixed(2)}s`;
    els.latCorr.textContent = `${Number(lat.post_corr || 0).toFixed(2)}s`;
    els.latLlm.textContent = `${Number(lat.llm || 0).toFixed(2)}s`;
    els.latTts.textContent = `${Number(lat.tts || 0).toFixed(2)}s`;

    els.barStt.style.width = `${Math.round((Number(lat.stt || 0) / total) * 100)}%`;
    els.barCorr.style.width = `${Math.round((Number(lat.post_corr || 0) / total) * 100)}%`;
    els.barLlm.style.width = `${Math.round((Number(lat.llm || 0) / total) * 100)}%`;
    els.barTts.style.width = `${Math.round((Number(lat.tts || 0) / total) * 100)}%`;
  }

  function renderRagInspector() {
    if (!state.analysis) {
      els.ragContextBody.innerHTML = `<p class="muted-placeholder">Sau khi phân tích CV/JD, danh sách Skill Gaps, Whisper Hotwords và câu hỏi truy xuất từ RAG 2.0 sẽ hiển thị tại đây.</p>`;
      return;
    }

    const a = state.analysis;
    const gapsHtml = (a.skill_gaps || []).length
      ? a.skill_gaps.map((g) => `<span class="tag tag-gap">${escapeHtml(g)}</span>`).join("")
      : `<span class="muted-placeholder">Chưa xác định</span>`;

    const kwsHtml = (a.tech_keywords || []).length
      ? a.tech_keywords.map((k) => `<span class="tag">${escapeHtml(k)}</span>`).join("")
      : `<span class="muted-placeholder">Mặc định</span>`;

    const qsHtml = (state.plannedQuestions || [])
      .slice(0, 5)
      .map(
        (q) =>
          `<li><strong>[${escapeHtml(q.topic)} | ${escapeHtml(q.difficulty)}]</strong> ${escapeHtml(q.question)}</li>`
      )
      .join("");

    const memStrengths = (state.memoryNotes.strengths || [])
      .map((n) => `<span class="tag tag-ok">${escapeHtml(n)}</span>`)
      .join("");
    const memGaps = (state.memoryNotes.gaps || [])
      .map((n) => `<span class="tag tag-gap">${escapeHtml(n)}</span>`)
      .join("");

    const memSection =
      memStrengths || memGaps
        ? `<div>
            <h3 class="rag-block-title">Episodic Memory (tự động cập nhật)</h3>
            <div class="tag-list">${memStrengths}${memGaps}</div>
          </div>`
        : "";

    const fallbackNote = a.used_fallback
      ? `<p class="guard-note">CV-JD Analyzer dùng chế độ dự phòng (${escapeHtml(a.error_detail)}).</p>`
      : "";

    els.ragModeBadge.textContent = state.ragMode.includes("BM25-only") ? "BM25 fallback" : "Hybrid RRF";
    els.ragContextBody.innerHTML = `
      ${fallbackNote}
      <div>
        <h3 class="rag-block-title">Tóm tắt hồ sơ</h3>
        <p style="margin:0;color:var(--text-primary);">${escapeHtml(a.candidate_summary)}</p>
      </div>
      <div>
        <h3 class="rag-block-title">Skill Gaps cần khai thác</h3>
        <div class="tag-list">${gapsHtml}</div>
      </div>
      <div>
        <h3 class="rag-block-title">Whisper Hotwords &amp; Post-Correction</h3>
        <div class="tag-list">${kwsHtml}</div>
      </div>
      ${memSection}
      <div>
        <h3 class="rag-block-title">Top 5 câu hỏi từ RAG 2.0 (nạp ${state.plannedQuestions.length}/${state.questionBankSize})</h3>
        <ol class="planned-q-list">${qsHtml}</ol>
      </div>
    `;
  }

  function applyTurnResponse(data) {
    state.turnCount = data.turn_count;
    if (data.memory_notes) {
      state.memoryNotes = data.memory_notes;
    }
    appendMessage("user", data.corrected_asr);
    appendMessage("assistant", data.reply, data.audio_url);
    updateTopicStrip(data.current_question);
    renderAsrDiff(data);
    renderSpeechMetrics(data.speech_metrics);
    renderLatency(data.latency);
    renderRagInspector();

    if (data.audio_url) {
      playAiAudio(data.audio_url, true);
    }
    if (data.tts_warning) {
      showConsoleAlert(`Cảnh báo TTS: ${data.tts_warning}`);
    } else {
      showConsoleAlert("");
    }
  }

  async function checkHealth() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) throw new Error("Health check failed");
      const data = await res.json();
      state.questionBankSize = data.question_bank_size || 80;
      els.ragBankMeta.textContent = `Kho ${state.questionBankSize} câu hỏi RAG 2.0 (Whisper ${data.whisper_model}, ${data.whisper_device})`;

      if (data.ollama && data.ollama.online && data.ollama.model_ready) {
        els.ollamaPill.className = "status-pill status-online";
        els.ollamaStatusText.textContent = `Ollama sẵn sàng (${data.ollama.model})`;
      } else if (data.ollama && data.ollama.online) {
        els.ollamaPill.className = "status-pill status-offline";
        els.ollamaStatusText.textContent = `Thiếu model ${data.ollama.model}`;
      } else {
        els.ollamaPill.className = "status-pill status-offline";
        els.ollamaStatusText.textContent = "Ollama chưa bật";
      }

      if (Array.isArray(data.samples) && data.samples.length > 0) {
        els.sampleSelect.innerHTML = `<option value="">Mẫu audio có sẵn…</option>`;
        data.samples.forEach((s) => {
          const opt = document.createElement("option");
          opt.value = s.id;
          opt.textContent = s.filename;
          els.sampleSelect.appendChild(opt);
        });
      }
    } catch {
      els.ollamaPill.className = "status-pill status-offline";
      els.ollamaStatusText.textContent = "Mất kết nối server";
    }
  }

  async function handleStartSession(ev) {
    ev.preventDefault();
    setSetupError("");
    showConsoleAlert("");
    setBusy(true, "Đang phân tích CV/JD & truy xuất RAG 2.0…");

    try {
      const formData = new FormData();
      formData.append("role_topic", els.roleInput.value.trim());
      if (els.levelSelect) {
        formData.append("candidate_level", els.levelSelect.value);
      }
      formData.append("jd_text", els.jdInput.value.trim());
      if (state.sessionId) {
        formData.append("session_id", state.sessionId);
      }
      if (els.cvFile.files && els.cvFile.files[0]) {
        formData.append("cv_file", els.cvFile.files[0]);
      }

      const res = await fetch("/api/session/start", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Không thể khởi tạo phiên phỏng vấn.");
      }

      state.sessionId = data.session_id;
      state.active = true;
      state.turnCount = 0;
      state.analysis = data.analysis;
      state.plannedQuestions = data.planned_questions || [];
      state.ragMode = data.rag_mode || "Hybrid RRF";
      state.questionBankSize = data.question_bank_size || state.questionBankSize;
      state.contextKeywords = (data.analysis.tech_keywords || []).join(", ");
      state.memoryNotes = { strengths: [], gaps: [] };

      els.transcriptList.innerHTML = "";
      appendMessage("assistant", data.greeting, data.audio_url);
      updateTopicStrip(data.current_question);
      renderRagInspector();

      // Collapse setup panel so the live stage and console take center focus
      els.setupPanel.hidden = true;
      els.toggleSetupBtn.setAttribute("aria-expanded", "false");

      if (data.audio_url) {
        playAiAudio(data.audio_url, true);
      }
      if (data.tts_warning) {
        showConsoleAlert(`Cảnh báo TTS: ${data.tts_warning}`);
      }
    } catch (err) {
      setSetupError(err.message || "Lỗi khởi tạo phiên.");
    } finally {
      setBusy(false);
    }
  }

  async function sendAudioBlob(blob, filename = "recording.webm") {
    if (!state.sessionId) return;
    showConsoleAlert("");
    setBusy(true, "Đang nhận dạng giọng nói & tổng hợp phản hồi…");

    try {
      const formData = new FormData();
      formData.append("audio", blob, filename);
      formData.append("language", els.langSelect.value);
      formData.append("use_post_correction", els.postCorrToggle.checked ? "true" : "false");
      formData.append("context_keywords", state.contextKeywords);

      const res = await fetch(`/api/session/${encodeURIComponent(state.sessionId)}/voice`, {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Lỗi xử lý giọng nói.");
      }
      applyTurnResponse(data);
    } catch (err) {
      showConsoleAlert(err.message || "Không thể xử lý đoạn ghi âm.", true);
    } finally {
      setBusy(false);
      els.recTimer.textContent = "00:00";
    }
  }

  async function startRecording() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showConsoleAlert(
        "Trình duyệt không hỗ trợ hoặc đang chặn Micro (trên điện thoại LAN cần mở bằng HTTPS). Bạn có thể dùng Tải audio hoặc nhập văn bản dự phòng.",
        true
      );
      return;
    }

    try {
      showConsoleAlert("");
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      state.mediaStream = stream;
      state.audioChunks = [];

      const mimeCandidates = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg"];
      const mimeType = mimeCandidates.find((m) => window.MediaRecorder && MediaRecorder.isTypeSupported(m)) || "";
      const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      state.mediaRecorder = recorder;

      recorder.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) state.audioChunks.push(e.data);
      };

      recorder.onstop = () => {
        const ext = mimeType.includes("mp4") ? ".m4a" : mimeType.includes("ogg") ? ".ogg" : ".webm";
        const blob = new Blob(state.audioChunks, { type: mimeType || "audio/webm" });
        if (state.mediaStream) {
          state.mediaStream.getTracks().forEach((t) => t.stop());
          state.mediaStream = null;
        }
        stopWaveform();
        if (blob.size > 0) {
          sendAudioBlob(blob, `recording${ext}`);
        } else {
          showConsoleAlert("Không thu được dữ liệu âm thanh. Hãy thử ghi âm lại.", true);
        }
      };

      // Live Web Audio API waveform + Tự động ngắt khi ngừng nói 1.6s (VAD client-side chạy mọi trình duyệt)
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (AudioCtx) {
        state.audioCtx = new AudioCtx();
        const source = state.audioCtx.createMediaStreamSource(stream);
        state.analyser = state.audioCtx.createAnalyser();
        state.analyser.fftSize = 1024;
        source.connect(state.analyser);

        const vadBuf = new Float32Array(state.analyser.fftSize);
        let hasSpoken = false;
        let silenceStartMs = null;
        if (els.handsfreeToggle && els.handsfreeToggle.checked) {
          state.vadIntervalId = setInterval(() => {
            if (!state.recording || !state.analyser) return;
            state.analyser.getFloatTimeDomainData(vadBuf);
            let sum = 0;
            for (let i = 0; i < vadBuf.length; i++) sum += vadBuf[i] * vadBuf[i];
            const rms = Math.sqrt(sum / vadBuf.length);
            if (rms > 0.02) {
              hasSpoken = true;
              silenceStartMs = null;
            } else if (hasSpoken) {
              if (!silenceStartMs) silenceStartMs = Date.now();
              else if (Date.now() - silenceStartMs >= 1600) {
                stopRecording();
              }
            }
          }, 120);
        }
      }

      recorder.start();
      state.recording = true;
      state.recStartMs = Date.now();
      els.recordBtn.classList.add("is-recording");
      els.recordBtn.setAttribute("aria-pressed", "true");
      els.recordBtn.setAttribute("aria-label", "Dừng ghi âm và gửi câu trả lời");
      els.recStateLabel.textContent = "Đang ghi âm… Nhấn lại để dừng và gửi";
      els.recStateLabel.classList.add("is-recording");
      els.recTimer.textContent = "00:00";

      state.timerId = setInterval(() => {
        els.recTimer.textContent = formatDuration(Date.now() - state.recStartMs);
      }, 250);

      startWaveformLoop();
      syncControls();
    } catch (err) {
      showConsoleAlert(`Không thể truy cập micro: ${err.message}. Hãy kiểm tra quyền micro hoặc nhập văn bản dự phòng.`, true);
    }
  }

  function stopRecording() {
    if (!state.recording || !state.mediaRecorder) return;
    state.recording = false;
    if (state.vadIntervalId) {
      clearInterval(state.vadIntervalId);
      state.vadIntervalId = null;
    }
    if (state.timerId) {
      clearInterval(state.timerId);
      state.timerId = null;
    }
    els.recordBtn.classList.remove("is-recording");
    els.recordBtn.setAttribute("aria-pressed", "false");
    els.recordBtn.setAttribute("aria-label", "Bắt đầu ghi âm câu trả lời");
    state.mediaRecorder.stop();
  }

  // ===== Live Hands-Free ASR (Hiện từng chữ · Ngừng 1.8s tự gửi · AI nói xong tự mở mic) =====
  const SpeechRecognitionAPI = window.SpeechRecognition || window.webkitSpeechRecognition || null;
  let liveRecognition = null;
  let liveFinalTranscript = "";
  let liveInterimTranscript = "";
  let liveSilenceTimer = null;
  let liveActive = false;

  function isHandsFreeMode() {
    return Boolean(els.handsfreeToggle && els.handsfreeToggle.checked && SpeechRecognitionAPI);
  }

  function clearLiveSilenceTimer() {
    if (liveSilenceTimer) {
      clearTimeout(liveSilenceTimer);
      liveSilenceTimer = null;
    }
  }

  function stopLiveRecognition(shouldSend = false) {
    clearLiveSilenceTimer();
    liveActive = false;
    state.recording = false;
    if (state.timerId) {
      clearInterval(state.timerId);
      state.timerId = null;
    }
    els.recordBtn.classList.remove("is-recording");
    els.recordBtn.setAttribute("aria-pressed", "false");
    els.recStateLabel.classList.remove("is-recording");

    const rec = liveRecognition;
    liveRecognition = null;
    if (rec) {
      try {
        rec.onresult = null;
        rec.onend = null;
        rec.onerror = null;
        rec.stop();
      } catch {}
    }

    const fullText = `${liveFinalTranscript} ${liveInterimTranscript}`.replace(/\s+/g, " ").trim();
    liveFinalTranscript = "";
    liveInterimTranscript = "";

    if (shouldSend && fullText && state.sessionId && !state.busy) {
      els.textInput.value = fullText;
      sendTextAnswer(fullText);
    } else {
      syncControls();
    }
  }

  function startLiveRecognition() {
    if (!state.active || state.busy || liveActive || !SpeechRecognitionAPI) return;
    showConsoleAlert("");
    liveFinalTranscript = "";
    liveInterimTranscript = "";
    els.textInput.value = "";

    const rec = new SpeechRecognitionAPI();
    liveRecognition = rec;
    const langVal = els.langSelect ? els.langSelect.value : "vi";
    rec.lang = langVal === "en" ? "en-US" : "vi-VN";
    rec.continuous = true;
    rec.interimResults = true;
    rec.maxAlternatives = 1;

    rec.onstart = () => {
      liveActive = true;
      state.recording = true;
      state.recStartMs = Date.now();
      els.recordBtn.classList.add("is-recording");
      els.recordBtn.setAttribute("aria-pressed", "true");
      els.recStateLabel.textContent = "Đang nghe trực tiếp… (ngừng nói 1.8s sẽ tự động gửi)";
      els.recStateLabel.classList.add("is-recording");
      els.recTimer.textContent = "00:00";
      state.timerId = setInterval(() => {
        els.recTimer.textContent = formatDuration(Date.now() - state.recStartMs);
      }, 250);
      syncControls();
    };

    rec.onresult = (event) => {
      let finalChunk = "";
      let interimChunk = "";
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const transcript = event.results[i][0].transcript;
        if (event.results[i].isFinal) {
          finalChunk += transcript + " ";
        } else {
          interimChunk += transcript;
        }
      }
      if (finalChunk) liveFinalTranscript += finalChunk;
      liveInterimTranscript = interimChunk;

      const liveText = `${liveFinalTranscript}${liveInterimTranscript}`.replace(/\s+/g, " ").trim();
      els.textInput.value = liveText;
      els.recStateLabel.textContent = liveText
        ? `Đang nghe: "${liveText.slice(-80)}"`
        : "Đang nghe trực tiếp…";

      // Reset đồng hồ im lặng: sau 1.8s ngừng nói sẽ tự động ngắt và gửi ngay!
      clearLiveSilenceTimer();
      if (liveText.length > 0) {
        liveSilenceTimer = setTimeout(() => {
          if (liveActive) stopLiveRecognition(true);
        }, 1800);
      }
    };

    rec.onerror = (event) => {
      if (event.error === "no-speech") return;
      showConsoleAlert(`Lỗi Live ASR (${event.error}). Bạn có thể tắt 'Live rảnh tay' để dùng Whisper Local.`, true);
      stopLiveRecognition(false);
    };

    rec.onend = () => {
      if (liveActive) {
        const hasText = `${liveFinalTranscript} ${liveInterimTranscript}`.trim().length > 0;
        stopLiveRecognition(hasText);
      }
    };

    try {
      rec.start();
    } catch (err) {
      showConsoleAlert(`Không mở được Live Mic: ${err.message}`, true);
      stopLiveRecognition(false);
    }
  }

  async function sendTextAnswer(text) {
    if (!text || !state.sessionId) return;
    showConsoleAlert("");
    setBusy(true, "AI Interviewer đang suy nghĩ…");

    try {
      const res = await fetch(`/api/session/${encodeURIComponent(state.sessionId)}/text`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Lỗi gửi câu trả lời.");
      els.textInput.value = "";
      applyTurnResponse(data);
    } catch (err) {
      showConsoleAlert(err.message || "Không thể xử lý câu trả lời.", true);
    } finally {
      setBusy(false);
    }
  }

  async function handleTextSubmit(ev) {
    ev.preventDefault();
    const text = els.textInput.value.trim();
    if (!text || !state.sessionId) return;
    await sendTextAnswer(text);
  }

  async function handleSampleRun() {
    const sampleId = els.sampleSelect.value;
    if (!sampleId || !state.sessionId) return;
    showConsoleAlert("");
    setBusy(true, `Đang chạy mẫu ${sampleId}.wav qua STT + Post-Correction…`);

    try {
      const res = await fetch(`/api/session/${encodeURIComponent(state.sessionId)}/sample`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sample_id: sampleId,
          language: els.langSelect.value,
          use_post_correction: els.postCorrToggle.checked,
          context_keywords: state.contextKeywords,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Lỗi chạy file mẫu.");
      applyTurnResponse(data);
    } catch (err) {
      showConsoleAlert(err.message || "Không thể chạy mẫu audio.", true);
    } finally {
      setBusy(false);
    }
  }

  async function handleEvaluate() {
    if (!state.sessionId || state.turnCount === 0) return;
    setBusy(true, "Đang chấm điểm Rubric 4 tiêu chí…");

    try {
      const res = await fetch(`/api/session/${encodeURIComponent(state.sessionId)}/evaluate`, {
        method: "POST",
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Không thể chấm điểm Rubric.");

      state.lastRubricMarkdown = data.markdown || "";
      const s = data.speech_summary;
      els.rubricMeta.textContent =
        Number(s.total_duration_sec) > 0
          ? `${data.role_topic} — ${s.turn_count} lượt, tổng ${s.total_duration_sec}s, ${s.avg_wpm} WPM, khoảng lặng ${Math.round(
              s.avg_pause_ratio * 100
            )}%, ${s.total_fillers} từ đệm`
          : `${data.role_topic} — Chế độ nhập văn bản (${s.turn_count} lượt, không đo Speech Metrics)`;

      const fallbackWarn = data.used_fallback
        ? `<p class="guard-note" style="margin:0 0 12px;">Lưu ý: Ollama không phản hồi JSON chuẩn — đang hiển thị điểm ước lượng dự phòng.</p>`
        : "";

      const criteriaHtml = data.criteria
        .map(
          (c) => `
          <div class="criterion-row">
            <div class="criterion-head">
              <span>${escapeHtml(c.name)}</span>
              <span class="tabular-nums">${Number(c.score).toFixed(1)} / 10</span>
            </div>
            <div class="criterion-bar-track">
              <div class="criterion-bar-fill" style="width:${Math.min(100, Math.max(0, Number(c.score) * 10))}%"></div>
            </div>
            <p class="criterion-comment">${escapeHtml(c.comment)}</p>
          </div>`
        )
        .join("");

      const reviews = Array.isArray(data.question_reviews) ? data.question_reviews : [];
      const reviewsHtml = reviews.length
        ? `<div class="rubric-list-box" style="margin-top:14px;">
            <h3>Phân tích chi tiết theo từng lượt</h3>
            <ul>${reviews
              .map(
                (r) =>
                  `<li><strong>Lượt ${escapeHtml(r.turn)} (${escapeHtml(r.topic)}):</strong> Đã nêu: ${escapeHtml(
                    r.covered
                  )} — <em>Còn thiếu/rủi ro:</em> ${escapeHtml(r.missing)}</li>`
              )
              .join("")}</ul>
          </div>`
        : "";

      const listHtml = (items) => items.map((x) => `<li>${escapeHtml(x)}</li>`).join("");

      els.rubricBody.innerHTML = `
        ${fallbackWarn}
        <div class="rubric-hero">
          <div>
            <span class="meta-text">Điểm tổng kết Rubric</span>
            <div class="rubric-score-big tabular-nums">${Number(data.overall_score).toFixed(2)} / 10</div>
          </div>
          <span class="meta-text tabular-nums">Thời gian chấm: ${Number(data.latency_sec).toFixed(2)}s</span>
        </div>
        <div class="rubric-criteria">${criteriaHtml}</div>
        ${reviewsHtml}
        <div class="rubric-lists">
          <div class="rubric-list-box">
            <h3>Điểm mạnh nổi bật</h3>
            <ul>${listHtml(data.strengths || [])}</ul>
          </div>
          <div class="rubric-list-box">
            <h3>Điểm cần cải thiện</h3>
            <ul>${listHtml(data.improvements || [])}</ul>
          </div>
          <div class="rubric-list-box">
            <h3>Khuyến nghị học tập</h3>
            <ul>${listHtml(data.recommendations || [])}</ul>
          </div>
        </div>
      `;

      els.rubricDialog.showModal();
    } catch (err) {
      showConsoleAlert(err.message || "Lỗi chấm điểm Rubric.", true);
    } finally {
      setBusy(false);
    }
  }

  async function performReset() {
    if (state.recording) stopRecording();
    if (state.sessionId) {
      fetch(`/api/session/${encodeURIComponent(state.sessionId)}/reset`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ role_topic: els.roleInput.value.trim() }),
      }).catch(() => {});
    }
    state.active = false;
    state.turnCount = 0;
    state.analysis = null;
    state.plannedQuestions = [];
    state.memoryNotes = { strengths: [], gaps: [] };

    els.transcriptList.innerHTML = "";
    els.transcriptList.appendChild(els.emptyState);
    els.emptyState.hidden = false;
    els.topicStrip.hidden = true;
    els.setupPanel.hidden = false;
    els.toggleSetupBtn.setAttribute("aria-expanded", "true");
    els.asrLangBadge.textContent = "Chờ lượt nói";
    els.asrDiffBody.innerHTML = `<p class="muted-placeholder">Bản ghi âm thô (Raw ASR) và bản chuẩn hóa thuật ngữ IT sẽ hiển thị tại đây sau mỗi lượt trả lời.</p>`;
    renderSpeechMetrics({ duration_sec: 0, wpm: 0, pause_ratio: 0, filler_count: 0 });
    renderLatency({ stt: 0, post_corr: 0, llm: 0, tts: 0, total: 0 });
    els.latencyTotal.textContent = "—";
    renderRagInspector();
    showConsoleAlert("");
    els.recStateLabel.textContent = "Bắt đầu phiên để kích hoạt micro";
    syncControls();
  }

  // Event bindings
  els.startForm.addEventListener("submit", handleStartSession);
  els.textForm.addEventListener("submit", handleTextSubmit);
  els.runSampleBtn.addEventListener("click", handleSampleRun);
  els.evaluateBtn.addEventListener("click", handleEvaluate);

  els.toggleSetupBtn.addEventListener("click", () => {
    const nextHidden = !els.setupPanel.hidden;
    els.setupPanel.hidden = nextHidden;
    els.toggleSetupBtn.setAttribute("aria-expanded", String(!nextHidden));
  });

  // Khi AI nói xong -> tự động mở mic ở chế độ Live rảnh tay (hỗ trợ cả SpeechRecognition lẫn Whisper VAD)
  els.aiAudioPlayer.addEventListener("ended", () => {
    const wantsHandsFree = Boolean(els.handsfreeToggle && els.handsfreeToggle.checked);
    if (wantsHandsFree && state.active && !state.busy && !state.recording && !liveActive) {
      setTimeout(() => {
        if (wantsHandsFree && state.active && !state.busy && !state.recording && !liveActive) {
          if (isHandsFreeMode()) startLiveRecognition();
          else startRecording();
        }
      }, 350);
    }
  });

  els.recordBtn.addEventListener("click", () => {
    if (liveActive) {
      stopLiveRecognition(true);
    } else if (state.recording) {
      stopRecording();
    } else if (isHandsFreeMode()) {
      startLiveRecognition();
    } else {
      startRecording();
    }
  });

  els.sampleSelect.addEventListener("change", syncControls);

  els.audioUploadInput.addEventListener("change", () => {
    const file = els.audioUploadInput.files && els.audioUploadInput.files[0];
    if (file && state.active && !state.busy) {
      sendAudioBlob(file, file.name);
    }
    els.audioUploadInput.value = "";
  });

  els.resetBtn.addEventListener("click", () => {
    if (state.turnCount > 0) {
      els.resetDialog.showModal();
    } else {
      performReset();
    }
  });

  els.cancelResetBtn.addEventListener("click", () => els.resetDialog.close());
  els.confirmResetBtn.addEventListener("click", () => {
    els.resetDialog.close();
    performReset();
  });

  els.closeRubricBtn.addEventListener("click", () => els.rubricDialog.close());
  els.copyRubricBtn.addEventListener("click", async () => {
    if (!state.lastRubricMarkdown) return;
    try {
      await navigator.clipboard.writeText(state.lastRubricMarkdown);
      els.copyRubricBtn.textContent = "Đã sao chép";
      setTimeout(() => {
        els.copyRubricBtn.textContent = "Sao chép Markdown";
      }, 1800);
    } catch {
      els.copyRubricBtn.textContent = "Không thể sao chép";
    }
  });

  // Warn before accidental reload with unsaved interview turns
  window.addEventListener("beforeunload", (ev) => {
    if (state.turnCount > 0) {
      ev.preventDefault();
    }
  });

  drawIdleWaveform();
  syncControls();
  checkHealth();
})();
