import copy
import os
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import soundfile as sf

import app
from benchmarks.wer_utils import compute_keyword_recall, compute_wer
from src.agents.analyzer import _ensure_str_list, _parse_json_object
from src.agents.evaluator import evaluate_interview
from src.agents.interviewer import InterviewerAgent, InterviewMemory, OllamaConnectionError
from src.audio.post_correction import _clean_llm_output, correct_asr_text_detailed
from src.audio.stt import transcribe_audio
from src.audio.tts import _normalize_text_for_tts
from src.rag.document_loader import PDFExtractionError, extract_text_from_pdf
from src.rag.retriever import HybridQuestionRetriever, extract_tech_keywords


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

    def test_rag_keywords_and_bm25_fallback(self):
        kws = extract_tech_keywords("Kinh nghiệm Python, FastAPI, RAG và Docker, Redis.")
        self.assertIn("Python", kws)
        self.assertIn("FastAPI", kws)
        self.assertIn("RAG", kws)

        retriever = HybridQuestionRetriever()
        retriever.dense_available = False  # Test BM25-only offline fallback
        qs = retriever.retrieve("Hybrid Search BM25 RAG", top_k=3)
        self.assertEqual(len(qs), 3)

    def test_analyzer_json_and_memory_deepcopy(self):
        self.assertEqual(_ensure_str_list("RAG, LLM, Python"), ["RAG", "LLM", "Python"])
        parsed = _parse_json_object('prefix {"a": 1, "b": ["x"]} suffix')
        self.assertEqual(parsed["a"], 1)

        agent = InterviewerAgent("AI Engineer")
        cloned = copy.deepcopy(agent)
        self.assertEqual(cloned.memory.role_topic, "AI Engineer")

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


if __name__ == "__main__":
    unittest.main()
