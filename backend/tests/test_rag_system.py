"""Tests for how RAGSystem (and the /api/query endpoint) handle content questions."""

import importlib
import sys
from pathlib import Path
from unittest.mock import MagicMock

import anthropic
import httpx
import pytest
from fastapi.testclient import TestClient

import rag_system as rag_module
from config import config
from tests.conftest import (
    COURSE_LINK,
    COURSE_TITLE,
    make_response,
    text_block,
    tool_use_block,
)

BACKEND_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture
def rag(monkeypatch, real_store, mock_anthropic):
    monkeypatch.setattr(rag_module, "VectorStore", MagicMock(return_value=real_store))
    return rag_module.RAGSystem(config)


def _script_content_search(client, answer="MCP lets AI apps connect to tools."):
    client.messages.create.side_effect = [
        make_response(
            [
                tool_use_block(
                    "search_course_content",
                    {"query": "how do AI apps connect to tools", "course_name": "MCP"},
                )
            ],
            stop_reason="tool_use",
        ),
        make_response([text_block(answer)]),
    ]


class TestRAGQuery:
    def test_registers_both_tools(self, rag):
        names = {d["name"] for d in rag.tool_manager.get_tool_definitions()}
        assert names == {"search_course_content", "get_course_outline"}

    def test_content_query_returns_answer_and_linked_sources(self, rag, mock_anthropic):
        _script_content_search(mock_anthropic)
        answer, sources = rag.query("How does MCP connect apps to tools?")

        assert answer == "MCP lets AI apps connect to tools."
        assert sources, "content query produced no sources"
        assert all(s["text"].startswith(COURSE_TITLE) for s in sources)
        assert all(s["link"].startswith(COURSE_LINK) for s in sources)

    def test_sources_reset_after_query(self, rag, mock_anthropic):
        _script_content_search(mock_anthropic)
        rag.query("q")

        assert rag.search_tool.last_sources == []
        assert rag.tool_manager.get_last_sources() == []

    def test_prompt_wrapped_but_raw_query_stored_in_history(self, rag, mock_anthropic):
        _script_content_search(mock_anthropic, answer="A1")
        sid = rag.session_manager.create_session()
        rag.query("What is MCP?", session_id=sid)

        sent = mock_anthropic.messages.create.call_args_list[0].kwargs["messages"][0][
            "content"
        ]
        assert sent == "Answer this question about course materials: What is MCP?"
        history = rag.session_manager.get_conversation_history(sid)
        assert "What is MCP?" in history and "A1" in history
        assert "Answer this question about course materials" not in history

    def test_api_error_propagates_out_of_query(self, rag, mock_anthropic):
        mock_anthropic.messages.create.side_effect = _not_found_error()
        with pytest.raises(anthropic.NotFoundError):
            rag.query("q")


# --------------------------------------------------------------------------- #
# HTTP layer: what the frontend sees
# --------------------------------------------------------------------------- #
def _not_found_error():
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    resp = httpx.Response(404, request=req)
    return anthropic.NotFoundError(
        "model: claude-sonnet-4-20250514", response=resp, body=None
    )


@pytest.fixture
def api(monkeypatch):
    """Import app.py with a mocked RAGSystem (no ChromaDB, no network)."""
    monkeypatch.chdir(BACKEND_DIR)  # app.py uses ../frontend and ../docs relative paths
    mock_rag = MagicMock()
    mock_rag.session_manager.create_session.return_value = "session_1"
    monkeypatch.setattr(rag_module, "RAGSystem", MagicMock(return_value=mock_rag))
    sys.modules.pop("app", None)
    app_module = importlib.import_module("app")
    yield TestClient(app_module.app), mock_rag
    sys.modules.pop("app", None)


class TestQueryEndpoint:
    def test_success_returns_answer_sources_and_session(self, api):
        client, mock_rag = api
        mock_rag.query.return_value = (
            "answer",
            [{"text": "C - Lesson 1", "link": "https://x/1"}],
        )

        r = client.post("/api/query", json={"query": "q"})

        assert r.status_code == 200
        assert r.json() == {
            "answer": "answer",
            "sources": [{"text": "C - Lesson 1", "link": "https://x/1"}],
            "session_id": "session_1",
        }

    def test_claude_error_becomes_500_which_ui_shows_as_query_failed(self, api):
        client, mock_rag = api
        mock_rag.query.side_effect = _not_found_error()

        r = client.post("/api/query", json={"query": "What is in lesson 1?"})

        assert r.status_code == 500
        assert "claude-sonnet-4-20250514" in r.json()["detail"]
