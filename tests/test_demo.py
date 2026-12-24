"""Ca hồi quy cho bản CS311. Không cần tải trọng số hay gọi dịch vụ ngoài."""
import json
import unittest
from unittest.mock import MagicMock, patch
from types import SimpleNamespace

from fastapi.testclient import TestClient
import web_server as web
from src.config import local_ollama_url
from src.agents.analyzer import CVJDAnalysis, generate_dynamic_questions
from src.agents.evaluator import evaluate_interview_structured, format_evaluation_markdown
from src.agents.interviewer import detect_answer_red_flags, InterviewerAgent
from src.agents.memory import InterviewMemory, TurnRecord
from src.audio.tts import text_to_speech
from src.rag.retriever import HybridQuestionRetriever
from benchmarks.run_benchmarks import benchmark_rag


def response(value):
    r = MagicMock()
    r.json.return_value = {"message": {"content": value}}
    return r


def scores():
    return {key: {"score": val, "comment": "Ví dụ kiểm tra"}
            for key, val in zip(("technical_accuracy", "technical_depth",
                                 "problem_solving", "communication_voice"), (8, 8, 8, 4))}


def turn(words, seconds=0, wpm=0, pause=0):
    return TurnRecord("Câu hỏi", words, words, wpm, 0, seconds, pause)


def evaluate(turns, payload):
    with patch("src.agents.evaluator.requests.post", return_value=response(json.dumps(payload))):
        return evaluate_interview_structured(InterviewMemory(turns=turns))


class DemoTests(unittest.TestCase):
    def test_negation_and_true_violation(self):
        for a in ("Em không bao giờ đưa API key lên GitHub.", "Em không hardcode API key.",
                  "Không nên commit API key lên GitHub."):
            self.assertFalse(any(sev for _, sev in detect_answer_red_flags(a)))
            self.assertEqual(evaluate([turn(a)], scores()).technical_accuracy.score, 8)
        for a in ("Em đưa API key lên GitHub.", "Em không hardcode API key nhưng em đưa API key lên GitHub."):
            self.assertEqual(evaluate([turn(a)], scores()).technical_accuracy.score, 6.5)
        self.assertTrue(any(sev for _, sev in detect_answer_red_flags("Em không kiểm tra hallucination.")))

    def test_schema_incomplete_invalid_and_nonfinite(self):
        self.assertTrue(evaluate([turn("Python")], {}).used_fallback)
        for entry in ({"score": 8}, {"comment":" " , "score":5}, {"comment":"x","score":False},
                      {"comment":"x","score":11}, {"comment":"x","score":float("nan")}):
            self.assertTrue(evaluate([turn("Python")], {**scores(), "technical_depth":entry}).used_fallback)

    def test_mixed_voice_and_text(self):
        v = turn("Một lượt nói", 10, 120, .21)
        t = turn("Một lượt gõ")
        result = evaluate([v, t], scores())
        self.assertFalse(result.used_fallback)
        self.assertEqual((result.avg_wpm, result.avg_pause_ratio, result.overall_score), (120, .21, 7))
        self.assertEqual(evaluate([t], scores()).overall_score, 7.6)

    def test_evidence_uses_real_answer_prefix(self):
        t = turn("Python | FastAPI " * 24)
        t.question_id = "rag_01"
        result = evaluate([t], scores())
        self.assertEqual(result.question_reviews[0].answer_excerpt, t.answer_corrected[:200])
        self.assertEqual(result.question_reviews[0].question_id, t.question_id)
        self.assertIn(r"Python \| FastAPI", format_evaluation_markdown(result, "AI"))

    def test_freeform_continues_then_wraps(self):
        agent = InterviewerAgent("Mobile Engineer", min_turns=6, max_turns=10)
        with patch("requests.post", return_value=response("Bạn giải quyết vấn đề đó ra sao?")):
            for i in range(10):
                ans = "Em dùng SQLite để lưu dữ liệu trên thiết bị di động."
                agent.respond(ans)
                agent.record_turn("Q", ans, ans, 0, 0, 0, answered_question=None)
                if not i:
                    self.assertFalse(agent.memory.interview_completed)
                    self.assertEqual(agent.memory.phase, "deep_dive")
                if agent.memory.interview_completed:
                    break
            self.assertTrue(agent.memory.interview_completed)

    def test_local_only(self):
        for url in ("https://example.org", "http://localhost.example.org","http://localhost:80@example.org"):
            with self.assertRaises(ValueError):
                local_ollama_url(url)
        self.assertEqual(local_ollama_url("http://127.0.0.1:11434/"), "http://127.0.0.1:11434")
        with self.assertRaises(ValueError):
            text_to_speech("Ví dụ", engine="edge")
        with patch("requests.post") as request:
            with self.assertRaises(ValueError):
                generate_dynamic_questions(CVJDAnalysis(), provider="gemini")
            client = TestClient(web.app)
            for provider in ("gemini", "openai_compat"):
                r = client.post("/api/session/start", data={"planner_provider":provider,"jd_text":"Python"})
                self.assertEqual(r.status_code, 400)
            request.assert_not_called()

    def test_voice_api_through_evaluation_reset(self):
        c = TestClient(web.app)
        fake_stt = SimpleNamespace(status="ok", text="Em dùng rắc kết hợp BM25.", duration_sec=4.0,
                                   detected_language="vi", latency_sec=.2, wpm=90, pause_ratio=.13, filler_count=0)
        with patch.object(web.retriever, "dense_available", False), patch.object(web, "text_to_speech", side_effect=FileNotFoundError()), \
             patch.object(web, "transcribe_audio", return_value=fake_stt), \
             patch("requests.post", side_effect=[response("Tôi sử dụng RAG kết hợp BM25."),
                                                  response("Cảm ơn bạn."),response(json.dumps(scores()))]):
            r = c.post("/api/session/start",data={"role_topic":"AI Engineer"})
            self.assertEqual(r.status_code,200)
            self.assertNotIn("expected_points",r.text)
            sid = r.json()["session_id"]
            base = "/api/session/"+sid
            with patch.object(web,"_cleanup_uploaded_audio"), patch("builtins.open", unittest.mock.mock_open()):
                v = c.post(base+"/voice", files={"audio":("demo.wav",b"mock","audio/wav")},
                           data={"context_keywords":"RAG, BM25", "use_post_correction":"true"})
            self.assertEqual(v.status_code, 200, v.text)
            self.assertEqual(v.json()["corrected_asr"],"Em dùng RAG kết hợp BM25.")
            self.assertEqual(v.json()["corr_reason"],"pronoun_drift")
            self.assertNotIn("expected_points",v.text)
            web._sessions[sid].memory.interview_completed = True
            self.assertEqual(c.post(base+"/text",json={"text":"Xin chào"}).status_code,409)
            out = c.post(base+"/evaluate").json()
            self.assertEqual(out["overall_score"],7)
            self.assertFalse(out["used_fallback"])
            self.assertEqual(out["question_reviews"][0]["answer_excerpt"],v.json()["corrected_asr"])
            self.assertEqual(c.post(base+"/reset",json={}).status_code,200)
            self.assertEqual(c.post(base+"/text",json={"text":"Xin chào"}).status_code,404)

    def test_benchmark_without_dense_labeled(self):
        with patch.object(HybridQuestionRetriever, "_ensure_embeddings", return_value=None):
            report = benchmark_rag()
        self.assertFalse(report["dense_available"])
        self.assertEqual(set(report["modes"]), {"bm25","sparse_rerank"})
        self.assertEqual((report["question_bank_size"],report["topics_total"],report["distinct_relevant_ids"]), (125,16,34))

    def test_session_persists_across_restart(self):
        import tempfile, os
        c = TestClient(web.app)
        with tempfile.TemporaryDirectory() as td:
            db_file = os.path.join(td, "test_sessions.db")
            with patch.object(web, "SESSION_DB_PATH", db_file), \
                 patch.object(web.retriever, "dense_available", False), \
                 patch.object(web, "text_to_speech", side_effect=FileNotFoundError()), \
                 patch("requests.post", side_effect=[response("Ghi nhận phần giải thích của bạn."), response(json.dumps(scores()))]):
                r = c.post("/api/session/start", data={"role_topic": "AI Engineer"})
                self.assertEqual(r.status_code, 200)
                sid = r.json()["session_id"]
                t = c.post(f"/api/session/{sid}/text", json={"text": "Em dùng RAG kết hợp BM25 và Redis cache."})
                self.assertEqual(t.status_code, 200)

                # Giả lập restart server bằng cách xóa sạch RAM cache _sessions
                web._sessions.clear()
                ev = c.post(f"/api/session/{sid}/evaluate")
                self.assertEqual(ev.status_code, 200, ev.text)
                self.assertEqual(ev.json()["speech_summary"]["turn_count"], 1)

                # Reset phải xóa cả trong SQLite
                c.post(f"/api/session/{sid}/reset", json={"role_topic": "AI Engineer"})
                web._sessions.clear()
                ev2 = c.post(f"/api/session/{sid}/evaluate")
                self.assertEqual(ev2.status_code, 400)

    def test_get_session_restore_and_wrapup_clean(self):
        import tempfile, os
        from src.agents.interviewer import _clean_reply_for_voice
        # Không cắt câu trả lời wrap_up khi truncate_after_question=False
        qa_text = "Lương thỏa thuận theo năng lực? Có đầy đủ BHXH theo luật và HR báo kết quả sau 3-5 ngày."
        self.assertIn("BHXH", _clean_reply_for_voice(qa_text, truncate_after_question=False))
        self.assertNotIn("BHXH", _clean_reply_for_voice(qa_text, truncate_after_question=True))

        c = TestClient(web.app)
        with tempfile.TemporaryDirectory() as td:
            db_file = os.path.join(td, "restore_sessions.db")
            with patch.object(web, "SESSION_DB_PATH", db_file), \
                 patch.object(web.retriever, "dense_available", False), \
                 patch.object(web, "text_to_speech", side_effect=FileNotFoundError()):
                r = c.post("/api/session/start", data={"role_topic": "AI Engineer"})
                self.assertEqual(r.status_code, 200)
                sid = r.json()["session_id"]
                web._sessions.clear()
                restored = c.get(f"/api/session/{sid}")
                self.assertEqual(restored.status_code, 200, restored.text)
                self.assertNotIn("expected_points", restored.text)
                self.assertEqual(restored.json()["session_id"], sid)
                self.assertGreaterEqual(len(restored.json()["history"]), 1)
                c.post(f"/api/session/{sid}/reset", json={"role_topic": "AI Engineer"})
                self.assertEqual(c.get(f"/api/session/{sid}").status_code, 404)
