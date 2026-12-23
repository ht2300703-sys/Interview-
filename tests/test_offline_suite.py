import copy
import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import numpy as np
import soundfile as sf

import app
import web_server
from fastapi.testclient import TestClient
from benchmarks.run_benchmarks import RAG_EVAL_QUERIES, compute_rag_metrics
from benchmarks.wer_utils import compute_keyword_recall, compute_wer
from src.agents.analyzer import _ensure_str_list, _parse_json_object
from src.agents.evaluator import evaluate_interview
from src.agents.interviewer import InterviewerAgent, InterviewMemory, OllamaConnectionError
from src.audio.post_correction import (
    _apply_phonetic_it_map,
    _clean_llm_output,
    _is_safe_llm_edit,
    correct_asr_text_detailed,
)
from src.audio.stt import transcribe_audio
from src.audio.tts import _normalize_text_for_tts
from src.rag.document_loader import PDFExtractionError, extract_text_from_pdf
from src.rag.retriever import DEFAULT_QUESTION_BANK, HybridQuestionRetriever, QuestionItem, extract_tech_keywords


class TestOfflineUnitSuite(unittest.TestCase):
    def test_tts_g2p_normalization_longest_first(self):
        out = _normalize_text_for_tts("Vị trí AI Engineer dùng RAG, KV Cache và FastAPI.")
        self.assertIn("ây ai en gi nia", out)
        self.assertNotIn("ây ây ai", out)
        self.assertIn("rắc", out)
        self.assertIn("cây vi két", out)
        self.assertIn("phát ây pi ai", out)

    def test_stt_edge_guards_empty_short_silent(self):
        res_missing = transcribe_audio("/tmp/non_existent_audio_file_12345.wav")
        self.assertEqual(res_missing.status, "empty_file")

        with tempfile.TemporaryDirectory() as td:
            short_wav = os.path.join(td, "short.wav")
            sf.write(short_wav, np.zeros(1600, dtype=np.float32), 16000)  # 0.1s
            self.assertEqual(transcribe_audio(short_wav).status, "too_short")

            silent_wav = os.path.join(td, "silent.wav")
            sf.write(silent_wav, np.zeros(16000, dtype=np.float32), 16000)  # 1.0s silence
            self.assertEqual(transcribe_audio(silent_wav).status, "silent")

    def test_post_correction_cleanup_and_fallback(self):
        self.assertEqual(_clean_llm_output('Bản đã sửa: "Em dùng RAG và Python."'), "Em dùng RAG và Python.")
        with patch("src.audio.post_correction.requests.post", side_effect=ConnectionError("down")):
            res = correct_asr_text_detailed("Em dùng RAG và Python.")
            self.assertTrue(res.used_fallback)
            self.assertEqual(res.text, "Em dùng RAG và Python.")

    def test_post_correction_phonetic_map_and_guards(self):
        # Kiểm tra sửa các lỗi từng gây tăng WER trên benchmark cũ
        fixed1 = _apply_phonetic_it_map("Em dùng rắc kết hợp BM25.", "RAG, BM25")
        self.assertEqual(fixed1, "Em dùng RAG kết hợp BM25.")

        fixed2 = _apply_phonetic_it_map("Hệ thống dùng FastAPI với Titan và đọc cơ.", "FastAPI, Python, Docker")
        self.assertEqual(fixed2, "Hệ thống dùng FastAPI với Python và Docker.")

        fixed3 = _apply_phonetic_it_map("Em sử dụng Redis làm kết để tối UL Latency khi gọi ATI.", "Redis, Cache, Latency, API")
        self.assertEqual(fixed3, "Em sử dụng Redis làm cache để tối ưu Latency khi gọi API.")

        fixed4 = _apply_phonetic_it_map("Để chạy LLM logo trên TUV RAM nhỏ em dùng Ollama.", "LLM, GPU, VRAM, Ollama")
        self.assertEqual(fixed4, "Để chạy LLM local trên GPU VRAM nhỏ em dùng Ollama.")

        # Chặn đổi đại từ 'em' -> 'tôi', chèn prompt và từ ghép lỗi
        ok_pronoun, reason_p = _is_safe_llm_edit("Em dùng RAG.", "Tôi sử dụng RAG.")
        self.assertFalse(ok_pronoun)
        self.assertEqual(reason_p, "pronoun_drift")

        ok_leak, reason_l = _is_safe_llm_edit("Để chạy LLM local.", "Giới thiệu bản thân: Để chạy LLM local.")
        self.assertFalse(ok_leak)
        self.assertEqual(reason_l, "prompt_leak")

        ok_mix, reason_m = _is_safe_llm_edit("Em dùng Redis để tối ưu latency.", "Em dùng Redis để tối ưuize latency.")
        self.assertFalse(ok_mix)
        self.assertEqual(reason_m, "mixed_token_artifact")

        # Giả lập LLM trả bản đổi đại từ -> guard phải giữ lại bản Tầng 1 sạch (WER = 0)
        fake_resp = MagicMock()
        fake_resp.json.return_value = {"message": {"content": "Tôi sử dụng RAG kết hợp BM25."}}
        with patch("src.audio.post_correction.requests.post", return_value=fake_resp):
            res = correct_asr_text_detailed("Em dùng rắc kết hợp BM25.", context_keywords="RAG, BM25")
            self.assertTrue(res.used_fallback)
            self.assertEqual(res.reason, "pronoun_drift")
            self.assertEqual(res.text, "Em dùng RAG kết hợp BM25.")

    def test_pdf_loader_edge_cases(self):
        self.assertEqual(extract_text_from_pdf(None), "")
        with self.assertRaises(PDFExtractionError):
            extract_text_from_pdf("/tmp/no_such_cv_12345.pdf")

        with tempfile.TemporaryDirectory() as td:
            bad_pdf = os.path.join(td, "corrupt.pdf")
            with open(bad_pdf, "wb") as f:
                f.write(b"not a real pdf")
            with self.assertRaises(PDFExtractionError):
                extract_text_from_pdf(bad_pdf)

    def test_question_bank_size_and_rag_modes(self):
        with open(DEFAULT_QUESTION_BANK, "r", encoding="utf-8") as f:
            items = json.load(f)
        self.assertGreaterEqual(len(items), 60)
        ids = [it["id"] for it in items]
        self.assertEqual(len(ids), len(set(ids)))

        kws = extract_tech_keywords("Kinh nghiệm Python, FastAPI, RAG và Docker, Redis.")
        self.assertIn("Python", kws)
        self.assertIn("FastAPI", kws)
        self.assertIn("RAG", kws)

        retriever = HybridQuestionRetriever()
        retriever.dense_available = False  # Test BM25-only offline fallback
        qs_bm25 = retriever.retrieve("Hybrid Search BM25 RAG", top_k=3, mode="bm25")
        qs_hybrid = retriever.retrieve("Hybrid Search BM25 RAG", top_k=3, mode="hybrid")
        self.assertEqual(len(qs_bm25), 3)
        self.assertEqual(len(qs_hybrid), 3)

        metrics = compute_rag_metrics(retriever, mode="bm25", top_k=5)
        self.assertGreater(metrics["recall_at_k"], 0.5)
        self.assertGreaterEqual(len(RAG_EVAL_QUERIES), 10)

    def test_analyzer_json_and_memory_deepcopy(self):
        self.assertEqual(_ensure_str_list("RAG, LLM, Python"), ["RAG", "LLM", "Python"])
        parsed = _parse_json_object('prefix {"a": 1, "b": ["x"]} suffix')
        self.assertEqual(parsed["a"], 1)

        agent = InterviewerAgent("AI Engineer")
        cloned = copy.deepcopy(agent)
        self.assertEqual(cloned.memory.role_topic, "AI Engineer")

    def test_greeting_history_and_turn_metadata_snapshot(self):
        q1 = QuestionItem("rag_01", "RAG", "Junior", "RAG là gì?", ["Giảm hallucination"], ["RAG", "hallucination"])
        q2 = QuestionItem("llm_01", "LLM", "Junior", "Self-Attention là gì?", ["O(n^2)"], ["Transformer", "Self-Attention"])
        agent = InterviewerAgent("AI Engineer")
        agent.reset("AI Engineer", planned_questions=[q1, q2])
        agent.add_assistant_message("Chào bạn, bắt đầu nhé.")
        self.assertEqual(agent.memory.history[-1]["role"], "assistant")

        # Giả lập đang ở câu hỏi q1, người dùng trả lời tốt -> respond() sẽ chuyển current_question sang q2
        agent.memory.advance_question()
        self.assertEqual(agent.memory.current_question.id, "rag_01")

        fake_reply = ("Tốt lắm, tiếp theo cho mình hỏi về Self-Attention nhé.", 0.5)
        long_answer = (
            "Em dùng RAG để truy xuất tài liệu nội bộ trước khi đưa vào LLM nhằm giảm hallucination "
            "và cập nhật tri thức mới mà không cần huấn luyện lại mô hình."
        )
        with patch.object(agent, "respond", wraps=agent.respond), patch(
            "src.agents.interviewer.requests.post"
        ) as mock_post, patch("app.text_to_speech", side_effect=FileNotFoundError("skip")):
            mock_resp = MagicMock()
            mock_resp.json.return_value = {"message": {"content": fake_reply[0]}}
            mock_post.return_value = mock_resp

            hist, _, _, _, updated_agent = app.process_text_turn(
                long_answer, [{"role": "assistant", "content": q1.question}], "AI Engineer", agent
            )

        # Turn vừa ghi phải gắn metadata của q1 (câu đã trả lời), KHÔNG phải q2 (câu mới chuyển sang)
        self.assertEqual(updated_agent.memory.current_question.id, "llm_01")
        self.assertEqual(updated_agent.memory.turns[-1].question_id, "rag_01")
        self.assertEqual(updated_agent.memory.turns[-1].topic, "RAG")
        self.assertTrue(len(updated_agent.memory.notes_strengths) >= 1)
        self.assertEqual(len(hist), 3)

    def test_gradio6_message_extraction_and_handlers(self):
        self.assertEqual(
            app._extract_message_text([{"type": "text", "text": "Câu hỏi 1?"}]),
            "Câu hỏi 1?",
        )
        agent = InterviewerAgent("AI Engineer")
        hist, audio_out, mic_out, msg, returned_agent = app.process_voice_turn(
            None, [], "Tự động (Việt + Anh)", True, "RAG", "AI Engineer", agent
        )
        self.assertEqual(hist, [])
        self.assertIsNone(audio_out)
        self.assertIn("Chưa có file ghi âm", msg)
        self.assertIs(returned_agent, agent)

    def test_atomic_turn_on_ollama_error(self):
        agent = InterviewerAgent("AI Engineer")
        with patch("src.agents.interviewer.requests.post", side_effect=ConnectionError("down")):
            with self.assertRaises(OllamaConnectionError):
                agent.respond("Em dùng RAG.")
        self.assertEqual(len(agent.memory.history), 1)  # Không bị bẩn history khi Ollama lỗi

    def test_evaluator_empty_and_wer_utils(self):
        msg, lat = evaluate_interview(InterviewMemory())
        self.assertIn("Chưa có lượt trả lời", msg)
        self.assertEqual(lat, 0.0)
        self.assertEqual(compute_wer("Em dùng RAG và Python", "Em dùng RAG và Python"), 0.0)
        self.assertEqual(compute_keyword_recall(["RAG", "Python"], "em dùng rag và python"), 1.0)

    def test_fastapi_web_studio_endpoints(self):
        client = TestClient(web_server.app)
        res_idx = client.get("/")
        self.assertEqual(res_idx.status_code, 200)
        self.assertIn("Voice Interview Studio", res_idx.text)

        res_health = client.get("/api/health")
        self.assertEqual(res_health.status_code, 200)
        self.assertGreaterEqual(res_health.json()["question_bank_size"], 60)

        # Kiểm tra chặn path traversal trên endpoint phát audio
        res_bad_audio = client.get("/api/audio/..%2F..%2Fetc%2Fpasswd")
        self.assertIn(res_bad_audio.status_code, (400, 404))

        # Kiểm tra luồng start -> text turn -> evaluate với mock Ollama/TTS
        web_server.retriever.dense_available = False
        with patch("web_server.text_to_speech", side_effect=FileNotFoundError("skip")):
            r_start = client.post("/api/session/start", data={"role_topic": "AI Engineer", "jd_text": ""})
        self.assertEqual(r_start.status_code, 200)
        sid = r_start.json()["session_id"]
        self.assertEqual(len(r_start.json()["planned_questions"]), 8)

        fake_resp = MagicMock()
        fake_resp.json.return_value = {"message": {"content": "Cảm ơn bạn, tiếp theo hãy nói về RAG Hybrid Search."}}
        with patch("src.agents.interviewer.requests.post", return_value=fake_resp), patch(
            "web_server.text_to_speech", side_effect=FileNotFoundError("skip")
        ):
            r_turn = client.post(
                f"/api/session/{sid}/text",
                json={"text": "Em đã xây dựng hệ thống RAG kết hợp BM25 và Vector Search bằng Python."},
            )
        self.assertEqual(r_turn.status_code, 200)
        self.assertEqual(r_turn.json()["turn_count"], 1)

        with patch("src.agents.evaluator.requests.post", side_effect=ConnectionError("offline")):
            r_eval = client.post(f"/api/session/{sid}/evaluate")
        self.assertEqual(r_eval.status_code, 200)
        self.assertEqual(len(r_eval.json()["criteria"]), 4)
        self.assertGreater(r_eval.json()["overall_score"], 0.0)

    def test_checklist_progression_no_topic_stuck_and_early_stop(self):
        from src.rag.retriever import QuestionItem

        planned = [
            QuestionItem("q1", "RAG", "Junior", "RAG là gì?", ["Giảm hallucination"], ["RAG", "hallucination"]),
            QuestionItem("q2", "RAG", "Middle", "Hybrid Search là gì?", ["BM25 + Dense"], ["BM25", "Hybrid"]),
            QuestionItem("q3", "LLM", "Middle", "KV Cache là gì?", ["Cache K và V"], ["KV Cache", "VRAM"]),
            QuestionItem("q4", "Python & Backend", "Junior", "Async trong Python là gì?", ["Event loop"], ["async", "Python"]),
        ]
        agent = InterviewerAgent("AI Engineer", min_turns=12, max_turns=18)
        agent.reset("AI Engineer", planned_questions=planned)

        # Checklist phải gom đúng 3 chủ đề độc nhất: RAG, LLM, Python & Backend
        self.assertEqual([c.topic for c in agent.memory.checklist], ["RAG", "LLM", "Python & Backend"])

        fake_resp = MagicMock()
        fake_resp.json.return_value = {"message": {"content": "Ghi nhận phần giải thích của bạn."}}
        asked_topics = []

        answers_by_topic = {
            "RAG": "Em dùng RAG để truy xuất tài liệu nội bộ giúp giảm hallucination cho LLM, cập nhật tri thức mới mà không cần fine-tune lại model, tối ưu latency tốt.",
            "LLM": "KV Cache lưu lại ma trận Key và Value của token trước đó trong VRAM để tránh tính lại mỗi bước autoregressive, giảm mạnh latency và tăng throughput.",
            "Python & Backend": "Trong Python, async dùng event loop xử lý đồng thời nhiều tác vụ I/O-bound như gọi API hay database mà không block luồng chính, cải thiện throughput rất tốt.",
        }

        # Lượt 1: giới thiệu -> Agent chọn chủ đề 1
        with patch("src.agents.interviewer.requests.post", return_value=fake_resp):
            agent.respond("Em là sinh viên năm 3 UIT, làm đồ án trợ lý phỏng vấn kỹ thuật.")
            asked_topics.append(agent.memory.current_question.topic)

            # Lượt 2: trả lời tốt chủ đề 1 -> phải chuyển sang chủ đề 2 (KHÔNG kẹt lại chủ đề 1!)
            agent.respond(answers_by_topic[asked_topics[-1]])
            asked_topics.append(agent.memory.current_question.topic)

            # Lượt 3: trả lời tốt chủ đề 2 -> chuyển sang chủ đề 3
            agent.respond(answers_by_topic[asked_topics[-1]])
            asked_topics.append(agent.memory.current_question.topic)

            # Lượt 4: trả lời tốt chủ đề 3 -> ĐỦ CHECKLIST -> chủ động Wrap-up ngay (dù chưa tới min_turns=12!)
            reply_wrap, _ = agent.respond(answers_by_topic[asked_topics[-1]])

        self.assertEqual(len(set(asked_topics)), 3)  # Không bị kẹt lặp lại 1 chủ đề
        self.assertTrue(agent.memory.is_checklist_complete())
        self.assertEqual(agent.memory.phase, "wrap_up")
        self.assertIn("checklist", reply_wrap.lower())

    def test_correction_intent_redirects_to_nlp_instead_of_redis(self):
        from src.rag.retriever import QuestionItem

        planned = [
            QuestionItem("sys_01", "AI System Design", "Middle", "Mở rộng in-memory session sang Redis?", ["Redis"], ["Redis", "session"]),
            QuestionItem("llm_01", "LLM", "Junior", "Self-Attention trong Transformer hoạt động thế nào?", ["Q K V"], ["NLP", "Transformer", "LLM"]),
            QuestionItem("rag_01", "RAG", "Junior", "RAG là gì và giảm hallucination ra sao?", ["RAG"], ["RAG", "NLP", "LLM"]),
        ]
        agent = InterviewerAgent("AI Engineer", min_turns=6, max_turns=10)
        agent.reset("AI Engineer", planned_questions=planned)
        agent.memory.current_question = planned[0]
        agent.memory.asked_question_ids.add("sys_01")

        reply, _ = agent.respond("Không phải ý của tôi là NLP Natural Language Processing")
        self.assertIn("nghe nhầm", reply.lower())
        self.assertIsNotNone(agent.memory.current_question)
        self.assertIn(agent.memory.current_question.topic, ("LLM", "RAG"))
        self.assertNotIn("redis", reply.lower())


if __name__ == "__main__":
    unittest.main()
