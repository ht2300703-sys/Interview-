"""Standalone local MCP Server (JSON-RPC 2.0 over stdio) cho CS311 AI Interviewer.

Không phụ thuộc thư viện bên ngoài; dùng trực tiếp các module local:
RAG 2.0 retriever, CV/JD analyzer, SQLite session store và Rubric evaluator.
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from dataclasses import asdict
from typing import Any

# Cho phép chạy trực tiếp `python src/mcp_server.py` từ mọi thư mục
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.agents.analyzer import analyze_cv_jd  # noqa: E402
from src.agents.evaluator import evaluate_interview_structured, format_evaluation_markdown  # noqa: E402
from src.agents.memory import InterviewMemory  # noqa: E402
from src.config import SESSION_DB_PATH  # noqa: E402
from src.rag.retriever import HybridQuestionRetriever, get_role_allowed_topics  # noqa: E402

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "cs311-interview-mcp", "version": "1.0.0"}

_retriever_singleton: HybridQuestionRetriever | None = None


def _get_retriever() -> HybridQuestionRetriever:
    global _retriever_singleton
    if _retriever_singleton is None:
        _retriever_singleton = HybridQuestionRetriever()
    return _retriever_singleton


def _load_memory_from_db(session_id: str, db_path: str | None = None) -> InterviewMemory | None:
    target_db = db_path or SESSION_DB_PATH
    if not session_id or not os.path.exists(target_db):
        return None
    with sqlite3.connect(target_db) as conn:
        row = conn.execute("SELECT payload FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
    if not row:
        return None
    data = json.loads(row[0])
    return InterviewMemory.from_dict(data["memory"])


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "search_question_bank",
        "description": "Truy xuất câu hỏi phỏng vấn kỹ thuật từ kho 125 câu RAG 2.0 (BM25 + Dense + RRF) lọc theo vai trò và cấp độ.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Từ khóa hoặc nội dung cần tìm câu hỏi."},
                "role_topic": {"type": "string", "description": "Vị trí ứng tuyển (mặc định: AI Engineer).", "default": "AI Engineer"},
                "target_level": {"type": "string", "description": "Cấp độ ứng viên: intern, fresher, junior, senior hoặc rỗng.", "default": ""},
                "top_k": {"type": "integer", "description": "Số câu hỏi trả về (1-15).", "default": 5},
                "mode": {"type": "string", "description": "Chế độ truy xuất: hybrid | bm25 | dense.", "default": "hybrid"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "analyze_cv_jd_tool",
        "description": "Phân tích CV và JD local để trích xuất dự án, kinh nghiệm, kỹ năng khớp/thiếu và từ khóa công nghệ.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "cv_text": {"type": "string", "description": "Nội dung văn bản CV.", "default": ""},
                "jd_text": {"type": "string", "description": "Nội dung mô tả công việc (JD).", "default": ""},
                "role_topic": {"type": "string", "description": "Vị trí ứng tuyển dự phòng.", "default": "AI Engineer"},
            },
        },
    },
    {
        "name": "get_interview_session",
        "description": "Đọc trạng thái và lịch sử phiên phỏng vấn đã lưu trong SQLite theo session_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string", "description": "Mã định danh phiên phỏng vấn."},
            },
            "required": ["session_id"],
        },
    },
    {
        "name": "evaluate_session_rubric",
        "description": "Chấm điểm Rubric 4 tiêu chí (Technical Accuracy, Depth, Problem Solving, Communication) cho một phiên phỏng vấn trong SQLite.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string", "description": "Mã định danh phiên phỏng vấn cần chấm điểm."},
            },
            "required": ["session_id"],
        },
    },
]


def call_tool(name: str, arguments: dict[str, Any] | None = None, db_path: str | None = None) -> dict[str, Any]:
    """Thực thi 1 tool MCP local và trả về kết quả JSON-serializable."""
    args = arguments if isinstance(arguments, dict) else {}

    if name == "search_question_bank":
        query = str(args.get("query", "")).strip()
        if not query:
            raise ValueError("Thiếu tham số bắt buộc 'query'.")
        role_topic = str(args.get("role_topic", "AI Engineer")).strip() or "AI Engineer"
        target_level = str(args.get("target_level", "")).strip() or None
        top_k = max(1, min(15, int(args.get("top_k", 5))))
        mode = str(args.get("mode", "hybrid")).strip().lower()
        if mode not in ("hybrid", "bm25", "dense"):
            mode = "hybrid"
        ret = _get_retriever()
        allowed = get_role_allowed_topics(role_topic)
        items = ret.retrieve(
            query=query,
            top_k=top_k,
            mode=mode,
            target_level=target_level,
            allowed_topics=allowed,
        )
        return {
            "role_topic": role_topic,
            "mode": mode,
            "question_bank_size": len(ret.items),
            "results": [
                {
                    "id": q.id,
                    "topic": q.topic,
                    "difficulty": q.difficulty,
                    "question": q.question,
                    "keywords": q.keywords,
                    "score": q.score,
                }
                for q in items
            ],
        }

    if name == "analyze_cv_jd_tool":
        cv_text = str(args.get("cv_text", ""))
        jd_text = str(args.get("jd_text", ""))
        role_topic = str(args.get("role_topic", "AI Engineer")).strip() or "AI Engineer"
        analysis = analyze_cv_jd(cv_text, jd_text, fallback_role=role_topic)
        return {
            "candidate_summary": analysis.candidate_summary,
            "projects": analysis.projects,
            "experiences": analysis.experiences,
            "awards_competitions": analysis.awards_competitions,
            "skills_matched": analysis.skills_matched,
            "skill_gaps": analysis.skill_gaps,
            "tech_keywords": analysis.tech_keywords,
            "search_query": analysis.search_query,
            "used_fallback": analysis.used_fallback,
        }

    if name == "get_interview_session":
        sid = str(args.get("session_id", "")).strip()
        if not sid:
            raise ValueError("Thiếu tham số bắt buộc 'session_id'.")
        mem = _load_memory_from_db(sid, db_path=db_path)
        if mem is None:
            raise ValueError(f"Không tìm thấy phiên phỏng vấn '{sid}'.")
        history = [
            {"role": m.get("role", ""), "content": m.get("content", "")}
            for m in mem.history
            if m.get("role") in ("user", "assistant")
        ]
        return {
            "session_id": sid,
            "role_topic": mem.role_topic,
            "candidate_level": mem.candidate_level,
            "phase": mem.phase,
            "turn_count": len(mem.turns),
            "interview_completed": mem.interview_completed,
            "completion_reason": mem.completion_reason,
            "running_avg_score": mem.running_avg_score(),
            "candidate_tier": mem.candidate_tier(),
            "checklist": mem.checklist_summary(),
            "history": history,
        }

    if name == "evaluate_session_rubric":
        sid = str(args.get("session_id", "")).strip()
        if not sid:
            raise ValueError("Thiếu tham số bắt buộc 'session_id'.")
        mem = _load_memory_from_db(sid, db_path=db_path)
        if mem is None or not mem.turns:
            raise ValueError(f"Phiên '{sid}' không tồn tại hoặc chưa có lượt trả lời nào.")
        res = evaluate_interview_structured(mem, temperature=0.0)
        md = format_evaluation_markdown(res, mem.role_topic)
        return {
            "session_id": sid,
            "role_topic": mem.role_topic,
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
            "used_fallback": res.used_fallback,
            "markdown": md,
        }

    raise KeyError(f"Tool không tồn tại: {name}")


def handle_jsonrpc_request(req: dict[str, Any], db_path: str | None = None) -> dict[str, Any] | None:
    """Xử lý một bản tin JSON-RPC 2.0 theo chuẩn MCP; trả về None nếu là notification."""
    req_id = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    if method == "notifications/initialized" or (req_id is None and method.startswith("notifications/")):
        return None

    def _ok(result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def _err(code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    if method == "initialize":
        return _ok(
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            }
        )

    if method == "ping":
        return _ok({})

    if method == "tools/list":
        return _ok({"tools": TOOL_DEFINITIONS})

    if method == "tools/call":
        tool_name = params.get("name", "")
        tool_args = params.get("arguments") or {}
        try:
            payload = call_tool(tool_name, tool_args, db_path=db_path)
            return _ok(
                {
                    "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                    "isError": False,
                }
            )
        except KeyError as exc:
            return _err(-32602, str(exc))
        except Exception as exc:
            return _ok(
                {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc)}, ensure_ascii=False)}],
                    "isError": True,
                }
            )

    return _err(-32601, f"Method not found: {method}")


def serve_stdio() -> None:
    """Chạy vòng lặp đọc JSON-RPC từ stdin và ghi phản hồi ra stdout."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
            continue

        resp = handle_jsonrpc_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    serve_stdio()
