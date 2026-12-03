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
