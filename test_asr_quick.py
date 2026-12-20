"""Công cụ tạm để test nhanh pipeline ASR (STT + Post-Correction) từ file âm thanh bất kỳ.

Cách dùng:
  1. CLI test 1 hoặc nhiều file / thư mục:
     .venv/bin/python test_asr_quick.py data/test_audio/vi_en_01.wav
     .venv/bin/python test_asr_quick.py /path/to/audio_folder --lang auto --no-corr
  2. Web UI kéo-thả file âm thanh (mặc định http://127.0.0.1:8002):
     .venv/bin/python test_asr_quick.py --web --port 8002
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import tempfile
from typing import Any

from src.audio.post_correction import correct_asr_text_detailed
from src.audio.stt import DEFAULT_HOTWORDS, transcribe_audio
from src.config import BASE_DIR, WHISPER_DEVICE, WHISPER_MODEL

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".ogg", ".webm", ".flac", ".mp4", ".aac", ".opus"}
SAMPLE_AUDIO_DIR = os.path.join(BASE_DIR, "data", "test_audio")


def collect_audio_files(paths: list[str]) -> list[str]:
    files: list[str] = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, names in os.walk(p):
                for name in sorted(names):
                    if os.path.splitext(name)[1].lower() in AUDIO_EXTS:
                        files.append(os.path.join(root, name))
        elif os.path.isfile(p):
            files.append(p)
        else:
            for matched in sorted(glob.glob(p)):
                if os.path.isfile(matched):
                    files.append(matched)
    return files


def run_single_asr(
    audio_path: str,
    language: str | None = "vi",
    use_post_correction: bool = True,
    context_keywords: str = "",
    last_question: str = "",
    model_name: str | None = None,
) -> dict[str, Any]:
    lang_code = language if language in ("vi", "en") else None
    kw_clean = (context_keywords or "").strip()
    hotwords = kw_clean.replace(",", " ") if kw_clean else DEFAULT_HOTWORDS

    stt_res = transcribe_audio(
        audio_path,
        language=lang_code,
        hotwords=hotwords,
        model_name=model_name,
    )

    corrected_text = stt_res.text
    corr_latency = 0.0
    corr_fallback = False
    corr_reason = "disabled"

    if stt_res.status == "ok" and stt_res.text and use_post_correction:
        corr_res = correct_asr_text_detailed(
            stt_res.text,
            context_keywords=kw_clean or DEFAULT_HOTWORDS.replace(" ", ", "),
            last_question=last_question,
        )
        corrected_text = corr_res.text
        corr_latency = corr_res.latency_sec
        corr_fallback = corr_res.used_fallback
        corr_reason = corr_res.reason
    elif stt_res.status != "ok":
        corr_reason = f"skipped ({stt_res.status})"

    return {
        "file": os.path.basename(audio_path),
        "path": audio_path,
        "status": stt_res.status,
        "detected_language": stt_res.detected_language,
        "duration_sec": stt_res.duration_sec,
        "speech_duration_sec": stt_res.speech_duration_sec,
        "wpm": stt_res.wpm,
        "pause_ratio": stt_res.pause_ratio,
        "filler_count": stt_res.filler_count,
        "stt_latency_sec": stt_res.latency_sec,
        "corr_latency_sec": corr_latency,
        "total_latency_sec": round(stt_res.latency_sec + corr_latency, 2),
        "corr_fallback": corr_fallback,
        "corr_reason": corr_reason,
        "raw_asr": stt_res.text,
        "corrected_asr": corrected_text,
    }


def _print_result(idx: int, total: int, res: dict[str, Any]) -> None:
    print(f"\n[{idx}/{total}] {res['file']}  (status={res['status']}, lang={res['detected_language'] or '-'})")
    print(
        f"  Metrics : dur={res['duration_sec']}s | speech={res['speech_duration_sec']}s | "
        f"wpm={res['wpm']} | pause={res['pause_ratio']} | filler={res['filler_count']}"
    )
    print(
        f"  Latency : stt={res['stt_latency_sec']}s | corr={res['corr_latency_sec']}s "
        f"(total={res['total_latency_sec']}s, reason={res['corr_reason']})"
    )
    print(f"  Raw ASR : {res['raw_asr']}")
    if res["corrected_asr"] != res["raw_asr"]:
        print(f"  PostCorr: {res['corrected_asr']}")


HTML_PAGE = """<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>ASR Quick Tester (Tạm)</title>
<style>
  :root { color-scheme: dark; }
  body { font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; max-width: 960px; margin: 24px auto; padding: 0 16px; }
  h1 { font-size: 1.35rem; margin-bottom: 4px; }
  .sub { color: #94a3b8; font-size: 0.9rem; margin-bottom: 16px; }
  .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; margin-bottom: 16px; }
  .row { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin-bottom: 12px; }
  label { font-size: 0.85rem; color: #cbd5e1; display: flex; flex-direction: column; gap: 4px; }
  input[type="text"], select { background: #0f172a; color: #e2e8f0; border: 1px solid #475569; border-radius: 6px; padding: 7px 10px; font-size: 0.9rem; }
  .dropzone { border: 2px dashed #475569; border-radius: 10px; padding: 24px; text-align: center; cursor: pointer; transition: border-color .15s; }
  .dropzone.drag { border-color: #38bdf8; background: #0c4a6e33; }
  button { background: #2563eb; color: #fff; border: none; border-radius: 6px; padding: 8px 14px; cursor: pointer; font-weight: 600; font-size: 0.9rem; }
  button:hover { background: #1d4ed8; }
  button.sec { background: #334155; font-weight: 500; }
  button.sec:hover { background: #475569; }
  .samples { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; }
  .res { border-left: 3px solid #38bdf8; padding: 12px 14px; background: #0f172a; border-radius: 6px; margin-top: 12px; }
  .res.err { border-left-color: #f87171; }
  .meta { font-size: 0.82rem; color: #94a3b8; margin: 4px 0 8px; }
  .txt-lbl { font-size: 0.78rem; text-transform: uppercase; color: #94a3b8; margin-top: 8px; }
  .txt { background: #1e293b; padding: 8px 10px; border-radius: 6px; margin-top: 2px; white-space: pre-wrap; line-height: 1.45; }
  audio { width: 100%; height: 34px; margin-top: 6px; }
</style>
</head>
<body>
  <h1>ASR Quick Tester (Tạm)</h1>
  <div class="sub" id="modelInfo">Đang tải thông tin model...</div>

  <div class="card">
    <div class="row">
      <label>Ngôn ngữ
        <select id="lang">
          <option value="vi" selected>Tiếng Việt (vi)</option>
          <option value="auto">Tự động (auto)</option>
          <option value="en">Tiếng Anh (en)</option>
        </select>
      </label>
      <label style="flex:1; min-width:240px;">Context keywords (tùy chọn)
        <input id="keywords" type="text" placeholder="RAG, LLM, Python, FastAPI, Docker, Redis..." />
      </label>
      <label style="flex-direction:row; align-items:center; gap:6px; margin-top:18px;">
        <input id="useCorr" type="checkbox" checked /> Bật ASR Post-Correction
      </label>
    </div>
    <div class="row">
      <label style="flex:1;">Câu hỏi ngữ cảnh (tùy chọn, dùng cho Post-Correction)
        <input id="lastQ" type="text" placeholder="Ví dụ: Hãy mô tả kiến trúc hệ thống RAG của bạn" />
      </label>
    </div>

    <div id="dropzone" class="dropzone">
      Kéo thả 1 hoặc nhiều file âm thanh vào đây (.wav, .mp3, .m4a, .webm, .ogg, .flac, .mp4) hoặc bấm để chọn file
      <input id="fileInput" type="file" accept="audio/*,.mp4,.webm,.m4a,.mp3,.wav,.ogg,.flac" multiple hidden />
    </div>

    <div class="samples" id="samples"></div>
  </div>

  <div id="status" class="sub"></div>
  <div id="results"></div>

<script>
const dropzone = document.getElementById('dropzone');
const fileInput = document.getElementById('fileInput');
const resultsEl = document.getElementById('results');
const statusEl = document.getElementById('status');

fetch('/api/info').then(r => r.json()).then(d => {
  document.getElementById('modelInfo').textContent = `Model: ${d.model} (${d.device})`;
  const box = document.getElementById('samples');
  if (d.samples.length) {
    const lbl = document.createElement('span');
    lbl.textContent = 'File mẫu sẵn có:';
    lbl.style.cssText = 'font-size:0.85rem;color:#94a3b8;align-self:center;';
    box.appendChild(lbl);
    d.samples.forEach(s => {
      const btn = document.createElement('button');
      btn.className = 'sec';
      btn.textContent = s;
      btn.onclick = () => runSample(s);
      box.appendChild(btn);
    });
  }
});

dropzone.onclick = () => fileInput.click();
dropzone.ondragover = e => { e.preventDefault(); dropzone.classList.add('drag'); };
dropzone.ondragleave = () => dropzone.classList.remove('drag');
dropzone.ondrop = e => {
  e.preventDefault();
  dropzone.classList.remove('drag');
  if (e.dataTransfer.files.length) runFiles(Array.from(e.dataTransfer.files));
};
fileInput.onchange = () => {
  if (fileInput.files.length) runFiles(Array.from(fileInput.files));
  fileInput.value = '';
};

function renderResult(res, audioUrl) {
  const div = document.createElement('div');
  div.className = 'res' + (res.status !== 'ok' ? ' err' : '');
  const same = res.raw_asr === res.corrected_asr;
  div.innerHTML = `
    <strong>${res.file}</strong> — <code>${res.status}</code> (lang: ${res.detected_language || '-'})
    <div class="meta">
      Dur: ${res.duration_sec}s (speech ${res.speech_duration_sec}s) | WPM: ${res.wpm} | Pause: ${res.pause_ratio} | Filler: ${res.filler_count}
      <br/>Latency: STT ${res.stt_latency_sec}s + PostCorr ${res.corr_latency_sec}s = <b>${res.total_latency_sec}s</b> (reason: ${res.corr_reason})
    </div>
    ${audioUrl ? `<audio controls src="${audioUrl}"></audio>` : ''}
    <div class="txt-lbl">Raw ASR</div>
    <div class="txt">${escapeHtml(res.raw_asr || '(trống)')}</div>
    <div class="txt-lbl">After Post-Correction ${same ? '(không đổi)' : '(đã sửa)'}</div>
    <div class="txt">${escapeHtml(res.corrected_asr || '(trống)')}</div>
  `;
  resultsEl.prepend(div);
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
}

async function runFiles(files) {
  for (let i = 0; i < files.length; i++) {
    const f = files[i];
    statusEl.textContent = `Đang xử lý [${i + 1}/${files.length}]: ${f.name}...`;
    const fd = new FormData();
    fd.append('audio', f);
    fd.append('language', document.getElementById('lang').value);
    fd.append('use_post_correction', document.getElementById('useCorr').checked);
    fd.append('context_keywords', document.getElementById('keywords').value);
    fd.append('last_question', document.getElementById('lastQ').value);
    try {
      const r = await fetch('/api/transcribe', { method: 'POST', body: fd });
      const data = await r.json();
      renderResult(data, URL.createObjectURL(f));
    } catch (err) {
      statusEl.textContent = `Lỗi: ${err}`;
    }
  }
  statusEl.textContent = `Xong ${files.length} file.`;
}

async function runSample(name) {
  statusEl.textContent = `Đang xử lý mẫu: ${name}...`;
  const fd = new FormData();
  fd.append('sample_name', name);
  fd.append('language', document.getElementById('lang').value);
  fd.append('use_post_correction', document.getElementById('useCorr').checked);
  fd.append('context_keywords', document.getElementById('keywords').value);
  fd.append('last_question', document.getElementById('lastQ').value);
  const r = await fetch('/api/transcribe-sample', { method: 'POST', body: fd });
  const data = await r.json();
  renderResult(data, `/api/sample-audio/${encodeURIComponent(name)}`);
  statusEl.textContent = `Xong mẫu ${name}.`;
}
</script>
</body>
</html>
"""


def _build_web_app(model_name: str | None = None):
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile
    from fastapi.responses import FileResponse, HTMLResponse

    app = FastAPI(title="ASR Quick Tester")

    @app.get("/", response_class=HTMLResponse)
    def index():
        return HTML_PAGE

    @app.get("/api/info")
    def info():
        samples = sorted(os.path.basename(p) for p in glob.glob(os.path.join(SAMPLE_AUDIO_DIR, "*.wav")))
        return {"model": model_name or WHISPER_MODEL, "device": WHISPER_DEVICE, "samples": samples}

    @app.get("/api/sample-audio/{filename}")
    def sample_audio(filename: str):
        path = os.path.abspath(os.path.join(SAMPLE_AUDIO_DIR, filename))
        if not path.startswith(os.path.abspath(SAMPLE_AUDIO_DIR)) or not os.path.isfile(path):
            raise HTTPException(status_code=404, detail="Không tìm thấy file mẫu.")
        return FileResponse(path, media_type="audio/wav")

    @app.post("/api/transcribe")
    async def transcribe_upload(
        audio: UploadFile = File(...),
        language: str = Form("vi"),
        use_post_correction: bool = Form(True),
        context_keywords: str = Form(""),
        last_question: str = Form(""),
    ):
        ext = os.path.splitext(audio.filename or "")[1].lower()
        if ext not in AUDIO_EXTS:
            ext = ".webm"
        raw = await audio.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(raw)
            tmp_path = tmp.name
        try:
            res = run_single_asr(
                tmp_path,
                language=language,
                use_post_correction=use_post_correction,
                context_keywords=context_keywords,
                last_question=last_question,
                model_name=model_name,
            )
            res["file"] = audio.filename or os.path.basename(tmp_path)
            return res
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    @app.post("/api/transcribe-sample")
    def transcribe_sample(
        sample_name: str = Form(...),
        language: str = Form("vi"),
        use_post_correction: bool = Form(True),
        context_keywords: str = Form(""),
        last_question: str = Form(""),
    ):
        path = os.path.abspath(os.path.join(SAMPLE_AUDIO_DIR, sample_name))
        if not path.startswith(os.path.abspath(SAMPLE_AUDIO_DIR)) or not os.path.isfile(path):
            raise HTTPException(status_code=404, detail="Không tìm thấy file mẫu.")
        return run_single_asr(
            path,
            language=language,
            use_post_correction=use_post_correction,
            context_keywords=context_keywords,
            last_question=last_question,
            model_name=model_name,
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Test nhanh ASR (STT + Post-Correction) từ file âm thanh bất kỳ.")
    parser.add_argument("inputs", nargs="*", help="Đường dẫn file âm thanh hoặc thư mục (bỏ trống khi dùng --web)")
    parser.add_argument("--web", action="store_true", help="Chạy giao diện web kéo-thả file âm thanh")
    parser.add_argument("--host", default="127.0.0.1", help="Host cho --web (mặc định 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8002, help="Cổng cho --web (mặc định 8002)")
    parser.add_argument("--lang", choices=["vi", "en", "auto"], default="vi", help="Ngôn ngữ Whisper (mặc định vi)")
    parser.add_argument("--no-corr", action="store_true", help="Tắt ASR Post-Correction, chỉ test raw Whisper")
    parser.add_argument("--keywords", default="", help="Từ khóa ngữ cảnh, cách nhau bằng dấu phẩy")
    parser.add_argument("--last-question", default="", help="Câu hỏi giả lập làm ngữ cảnh cho Post-Correction")
    parser.add_argument("--model", default=None, help="Override WHISPER_MODEL (vd: small, large-v3-turbo)")
    parser.add_argument("--out", default="", help="Xuất kết quả ra file JSON")
    args = parser.parse_args()

    if args.web:
        import uvicorn

        print(f"ASR Quick Tester UI: http://{args.host}:{args.port}")
        uvicorn.run(_build_web_app(model_name=args.model), host=args.host, port=args.port)
        return

    targets = collect_audio_files(args.inputs)
    if not targets:
        parser.error("Cần truyền ít nhất 1 file/thư mục âm thanh, hoặc chạy với cờ --web.")

    results: list[dict[str, Any]] = []
    for idx, path in enumerate(targets, start=1):
        res = run_single_asr(
            path,
            language=args.lang,
            use_post_correction=not args.no_corr,
            context_keywords=args.keywords,
            last_question=args.last_question,
            model_name=args.model,
        )
        results.append(res)
        _print_result(idx, len(targets), res)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\nĐã lưu kết quả vào: {args.out}")


if __name__ == "__main__":
    main()
