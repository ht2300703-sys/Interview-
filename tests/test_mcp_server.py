"""Unit tests cho standalone local MCP Server (src/mcp_server.py)."""

import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

import src.mcp_server as mcp
from src.agents.memory import InterviewMemory, TurnRecord


def _mock_ollama_response(content: str) -> MagicMock:
    r = MagicMock()
    r.json.return_value = {"message": {"content": content}}
    return r


def _write_sample_session(db_path: str, sid: str) -> None:
    mem = InterviewMemory(role_topic="AI Engineer", candidate_level="fresher")
    mem.history.append({"role": "assistant", "content": "Hãy giới thiệu dự án RAG của bạn."})
    mem.history.append({"role": "user", "content": "Em dùng BM25 kết hợp pgvector và Redis cache."})
    mem.turns.append(
        TurnRecord(
            question="Hãy giới thiệu dự án RAG của bạn.",
            answer_raw="Em dùng BM25 kết hợp pgvector và Redis cache.",
            answer_corrected="Em dùng BM25 kết hợp pgvector và Redis cache.",
            wpm=0.0,
            filler_count=0,
            duration_sec=0.0,
            pause_ratio=0.0,
        )
    )
    payload = json.dumps({"memory": mem.to_dict()}, ensure_ascii=False)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS sessions (session_id TEXT PRIMARY KEY, payload TEXT NOT NULL, updated_at REAL NOT NULL)"
        )
        conn.execute(
            "INSERT OR REPLACE INTO sessions (session_id, payload, updated_at) VALUES (?, ?, ?)",
            (sid, payload, time.time()),
        )


class TestMCPServer(unittest.TestCase):
    def test_initialize_and_tools_list(self):
        init_resp = mcp.handle_jsonrpc_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertEqual(init_resp["result"]["protocolVersion"], mcp.PROTOCOL_VERSION)
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "cs311-interview-mcp")

        self.assertIsNone(
            mcp.handle_jsonrpc_request({"jsonrpc": "2.0", "method": "notifications/initialized"})
        )

        list_resp = mcp.handle_jsonrpc_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tool_names = {t["name"] for t in list_resp["result"]["tools"]}
        self.assertEqual(
            tool_names,
            {"search_question_bank", "analyze_cv_jd_tool", "get_interview_session", "evaluate_session_rubric"},
        )

    def test_search_question_bank_and_analyze_cv_jd(self):
        ret = mcp._get_retriever()
        with patch.object(ret, "dense_available", False):
            resp = mcp.handle_jsonrpc_request(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "search_question_bank",
                        "arguments": {"query": "RAG chunking BM25", "role_topic": "AI Engineer", "top_k": 3, "mode": "bm25"},
                    },
                }
            )
        self.assertFalse(resp["result"]["isError"])
        data = json.loads(resp["result"]["content"][0]["text"])
        self.assertEqual(data["question_bank_size"], 125)
        self.assertEqual(len(data["results"]), 3)
        self.assertNotIn("expected_points", resp["result"]["content"][0]["text"])

        with patch("src.agents.analyzer.requests.post", side_effect=ConnectionError("offline")):
            cv_resp = mcp.handle_jsonrpc_request(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "analyze_cv_jd_tool",
                        "arguments": {
                            "cv_text": "Dự án Chatbot RAG dùng Python, FastAPI, Redis, Docker.",
                            "jd_text": "Tuyển AI Engineer biết Python, RAG, FastAPI.",
                            "role_topic": "AI Engineer",
                        },
                    },
                }
            )
        self.assertFalse(cv_resp["result"]["isError"])
        cv_data = json.loads(cv_resp["result"]["content"][0]["text"])
        self.assertIn("Python", cv_data["tech_keywords"])

    def test_session_read_and_evaluate_rubric(self):
        rubric_json = json.dumps(
            {
                "technical_accuracy": {"score": 8.0, "comment": "Nắm rõ BM25 và pgvector"},
                "technical_depth": {"score": 7.5, "comment": "Có dùng Redis cache"},
                "problem_solving": {"score": 8.0, "comment": "Tư duy rõ ràng"},
                "communication_voice": {"score": 8.0, "comment": "Trình bày mạch lạc"},
            }
        )
        with tempfile.TemporaryDirectory() as td:
            db_path = os.path.join(td, "mcp_sessions.db")
            _write_sample_session(db_path, "sess_01")

            get_resp = mcp.handle_jsonrpc_request(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {"name": "get_interview_session", "arguments": {"session_id": "sess_01"}},
                },
                db_path=db_path,
            )
            self.assertFalse(get_resp["result"]["isError"])
            sess = json.loads(get_resp["result"]["content"][0]["text"])
            self.assertEqual(sess["turn_count"], 1)
            self.assertEqual(sess["role_topic"], "AI Engineer")
            self.assertNotIn("expected_points", get_resp["result"]["content"][0]["text"])

            with patch("src.agents.evaluator.requests.post", return_value=_mock_ollama_response(rubric_json)):
                eval_resp = mcp.handle_jsonrpc_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 6,
                        "method": "tools/call",
                        "params": {"name": "evaluate_session_rubric", "arguments": {"session_id": "sess_01"}},
                    },
                    db_path=db_path,
                )
            self.assertFalse(eval_resp["result"]["isError"])
            ev = json.loads(eval_resp["result"]["content"][0]["text"])
            self.assertFalse(ev["used_fallback"])
            self.assertGreater(ev["overall_score"], 7.0)
            self.assertIn("Rubric", ev["markdown"])

    def test_stdio_subprocess_roundtrip(self):
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        script = os.path.join(project_root, "src", "mcp_server.py")
        lines = [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
        ]
        proc = subprocess.run(
            [sys.executable, script],
            input="\n".join(lines) + "\n",
            text=True,
            capture_output=True,
            timeout=15,
            cwd=project_root,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        outputs = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
        self.assertEqual([o["id"] for o in outputs], [1, 2, 3])
        self.assertEqual(len(outputs[2]["result"]["tools"]), 4)


if __name__ == "__main__":
    unittest.main()
