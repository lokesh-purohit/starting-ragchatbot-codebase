"""Shared fixtures for the RAG chatbot test suite.

All Anthropic calls are mocked: the suite never touches the network or bills an
API key. Tests marked ``live`` are the only exception and are deselected by
default (see ``[tool.pytest.ini_options]`` in pyproject.toml).
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from config import config
from models import Course, CourseChunk, Lesson
from vector_store import SearchResults, VectorStore

# Model IDs Anthropic has retired: calling them returns 404 not_found_error.
RETIRED_MODELS = {
    "claude-sonnet-4-20250514",
    "claude-opus-4-20250514",
    "claude-3-7-sonnet-20250219",
    "claude-3-5-sonnet-20241022",
    "claude-3-5-haiku-20241022",
    "claude-3-haiku-20240307",
}

COURSE_TITLE = "MCP: Build Rich-Context AI Apps with Anthropic"
COURSE_LINK = "https://example.com/mcp"


# --------------------------------------------------------------------------- #
# Course data
# --------------------------------------------------------------------------- #
@pytest.fixture
def sample_course():
    return Course(
        title=COURSE_TITLE,
        course_link=COURSE_LINK,
        instructor="Elie Schoppik",
        lessons=[
            Lesson(
                lesson_number=1, title="Why MCP", lesson_link=f"{COURSE_LINK}/lesson1"
            ),
            Lesson(
                lesson_number=2,
                title="MCP Architecture",
                lesson_link=f"{COURSE_LINK}/lesson2",
            ),
        ],
    )


@pytest.fixture
def sample_chunks():
    return [
        CourseChunk(
            content="Lesson 1 content: MCP standardizes how AI applications connect to tools and data sources.",
            course_title=COURSE_TITLE,
            lesson_number=1,
            chunk_index=0,
        ),
        CourseChunk(
            content="Lesson 2 content: The MCP architecture has hosts, clients and servers communicating over JSON-RPC.",
            course_title=COURSE_TITLE,
            lesson_number=2,
            chunk_index=1,
        ),
    ]


@pytest.fixture
def real_store(tmp_path, sample_course, sample_chunks):
    """A real ChromaDB-backed VectorStore in a temp dir, loaded with one course."""
    store = VectorStore(
        str(tmp_path / "chroma"), config.EMBEDDING_MODEL, config.MAX_RESULTS
    )
    store.add_course_metadata(sample_course)
    store.add_course_content(sample_chunks)
    return store


@pytest.fixture
def mock_store():
    store = MagicMock(spec=VectorStore)
    store.get_lesson_link.side_effect = lambda title, n: f"{COURSE_LINK}/lesson{n}"
    store.get_course_link.return_value = COURSE_LINK
    return store


def search_results(docs_and_lessons):
    """Build SearchResults from [(doc, lesson_number), ...]."""
    return SearchResults(
        documents=[d for d, _ in docs_and_lessons],
        metadata=[
            {"course_title": COURSE_TITLE, "lesson_number": n}
            for _, n in docs_and_lessons
        ],
        distances=[0.1] * len(docs_and_lessons),
    )


# --------------------------------------------------------------------------- #
# Fake Anthropic responses
# --------------------------------------------------------------------------- #
def text_block(text):
    return SimpleNamespace(type="text", text=text)


def thinking_block(thinking=""):
    # Real ThinkingBlocks have no `.text` attribute.
    return SimpleNamespace(type="thinking", thinking=thinking, signature="sig")


def tool_use_block(name, input, id="toolu_01"):
    return SimpleNamespace(type="tool_use", name=name, input=input, id=id)


def make_response(content, stop_reason="end_turn"):
    return SimpleNamespace(content=content, stop_reason=stop_reason)


@pytest.fixture
def mock_anthropic(monkeypatch):
    """Replace anthropic.Anthropic inside ai_generator with a mock client.

    Script responses with ``client.messages.create.side_effect = [...]`` and
    inspect requests via ``client.messages.create.call_args_list``.
    """
    import ai_generator

    client = MagicMock()
    monkeypatch.setattr(
        ai_generator.anthropic, "Anthropic", MagicMock(return_value=client)
    )
    return client


# --------------------------------------------------------------------------- #
# API test app
# --------------------------------------------------------------------------- #
# backend/app.py builds a RAGSystem (ChromaDB + embedding model) at import time,
# ingests ../docs on startup, and mounts ../frontend as static files -- none of
# which belong in a fast offline test run. ``build_test_app`` mirrors app.py's
# /api routes and response models against an injected RAGSystem, and replaces
# the static mount with a tiny "/" handler. test_api_endpoints.py has a guard
# test that fails if these routes drift from the real app's.
INDEX_HTML = "<!doctype html><html><head><title>Course Materials Assistant</title></head><body></body></html>"


def build_test_app(rag_system):
    from typing import List, Optional

    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import HTMLResponse
    from pydantic import BaseModel

    class QueryRequest(BaseModel):
        query: str
        session_id: Optional[str] = None

    class Source(BaseModel):
        text: str
        link: Optional[str] = None

    class QueryResponse(BaseModel):
        answer: str
        sources: List[Source]
        session_id: str

    class CourseStats(BaseModel):
        total_courses: int
        course_titles: List[str]

    app = FastAPI(title="Course Materials RAG System (test)")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["*"],
    )

    @app.post("/api/query", response_model=QueryResponse)
    async def query_documents(request: QueryRequest):
        try:
            session_id = (
                request.session_id or rag_system.session_manager.create_session()
            )
            answer, sources = rag_system.query(request.query, session_id)
            return QueryResponse(answer=answer, sources=sources, session_id=session_id)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/courses", response_model=CourseStats)
    async def get_course_stats():
        try:
            analytics = rag_system.get_course_analytics()
            return CourseStats(
                total_courses=analytics["total_courses"],
                course_titles=analytics["course_titles"],
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.delete("/api/session/{session_id}")
    async def delete_session(session_id: str):
        rag_system.session_manager.delete_session(session_id)
        return {"status": "ok"}

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return INDEX_HTML

    return app


@pytest.fixture
def mock_rag_system():
    """A RAGSystem stand-in with a real SessionManager and canned answers.

    Override per test, e.g. ``mock_rag_system.query.side_effect = RuntimeError("boom")``.
    """
    from session_manager import SessionManager

    rag = MagicMock()
    rag.session_manager = SessionManager(max_history=config.MAX_HISTORY)
    rag.query.return_value = (
        "MCP lets AI apps connect to tools.",
        [{"text": f"{COURSE_TITLE} - Lesson 1", "link": f"{COURSE_LINK}/lesson1"}],
    )
    rag.get_course_analytics.return_value = {
        "total_courses": 1,
        "course_titles": [COURSE_TITLE],
    }
    return rag


@pytest.fixture
def client(mock_rag_system):
    from fastapi.testclient import TestClient

    with TestClient(build_test_app(mock_rag_system)) as c:
        yield c


@pytest.fixture
def real_app(monkeypatch):
    """Import the real backend/app.py with RAGSystem mocked (no ChromaDB, no network).

    Needs ../frontend to exist relative to backend/ (it does in a repo checkout).
    Yields ``(app, mock_rag)``.
    """
    import importlib
    import sys
    from pathlib import Path

    import rag_system as rag_module

    monkeypatch.chdir(
        Path(__file__).resolve().parents[1]
    )  # app.py uses ../frontend, ../docs
    mock_rag = MagicMock()
    mock_rag.session_manager.create_session.return_value = "session_1"
    monkeypatch.setattr(rag_module, "RAGSystem", MagicMock(return_value=mock_rag))
    sys.modules.pop("app", None)
    yield importlib.import_module("app").app, mock_rag
    sys.modules.pop("app", None)
