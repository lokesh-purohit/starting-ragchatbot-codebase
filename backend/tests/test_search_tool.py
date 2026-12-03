"""Tests for CourseSearchTool.execute() and ToolManager source tracking."""

from unittest.mock import MagicMock

from config import config
from search_tools import CourseOutlineTool, CourseSearchTool, ToolManager
from tests.conftest import COURSE_LINK, COURSE_TITLE, search_results
from vector_store import SearchResults


# --------------------------------------------------------------------------- #
# Unit tests (mocked VectorStore)
# --------------------------------------------------------------------------- #
class TestExecuteWithMockStore:
    def test_formats_results_with_course_and_lesson_headers(self, mock_store):
        mock_store.search.return_value = search_results([("Doc A", 1), ("Doc B", 2)])
        out = CourseSearchTool(mock_store).execute(query="what is MCP")

        assert out == (
            f"[{COURSE_TITLE} - Lesson 1]\nDoc A\n\n"
            f"[{COURSE_TITLE} - Lesson 2]\nDoc B"
        )

    def test_forwards_filters_to_store(self, mock_store):
        mock_store.search.return_value = search_results([("Doc", 2)])
        CourseSearchTool(mock_store).execute(
            query="q", course_name="MCP", lesson_number=2
        )

        mock_store.search.assert_called_once_with(
            query="q", course_name="MCP", lesson_number=2
        )

    def test_tracks_deduplicated_sources_with_links(self, mock_store):
        mock_store.search.return_value = search_results([("a", 1), ("b", 1), ("c", 2)])
        tool = CourseSearchTool(mock_store)
        tool.execute(query="q")

        assert tool.last_sources == [
            {"text": f"{COURSE_TITLE} - Lesson 1", "link": f"{COURSE_LINK}/lesson1"},
            {"text": f"{COURSE_TITLE} - Lesson 2", "link": f"{COURSE_LINK}/lesson2"},
        ]

    def test_lesson_link_falls_back_to_course_link(self, mock_store):
        mock_store.get_lesson_link.side_effect = None
        mock_store.get_lesson_link.return_value = None
        mock_store.search.return_value = search_results([("a", 3)])
        tool = CourseSearchTool(mock_store)
        tool.execute(query="q")

        assert tool.last_sources[0]["link"] == COURSE_LINK

    def test_returns_store_error_verbatim(self, mock_store):
        mock_store.search.return_value = SearchResults.empty(
            "No course found matching 'Nope'"
        )
        out = CourseSearchTool(mock_store).execute(query="q", course_name="Nope")

        assert out == "No course found matching 'Nope'"

    def test_empty_results_message_includes_filters(self, mock_store):
        mock_store.search.return_value = search_results([])
        out = CourseSearchTool(mock_store).execute(
            query="q", course_name="MCP", lesson_number=2
        )

        assert out == "No relevant content found in course 'MCP' in lesson 2."

    def test_empty_results_do_not_set_sources(self, mock_store):
        mock_store.search.return_value = search_results([])
        tool = CourseSearchTool(mock_store)
        tool.execute(query="q")

        assert tool.last_sources == []

    def test_sources_accumulate_across_two_calls(self, mock_store):
        """A query may search twice (two tool rounds); both searches' sources are kept."""
        tool = CourseSearchTool(mock_store)
        mock_store.search.return_value = search_results([("a", 1)])
        tool.execute(query="first")
        mock_store.search.return_value = search_results([("b", 1), ("c", 2)])
        tool.execute(query="second")

        assert [s["text"] for s in tool.last_sources] == [
            f"{COURSE_TITLE} - Lesson 1",
            f"{COURSE_TITLE} - Lesson 2",
        ]

    def test_tool_manager_merges_sources_across_tools_and_resets(self, mock_store):
        mock_store.search.return_value = search_results([("a", 1)])
        mock_store._resolve_course_name.return_value = COURSE_TITLE
        mock_store.course_catalog = MagicMock()
        mock_store.course_catalog.get.return_value = {
            "metadatas": [{"course_link": COURSE_LINK, "lessons_json": "[]"}]
        }
        tm = ToolManager()
        tm.register_tool(CourseSearchTool(mock_store))
        tm.register_tool(CourseOutlineTool(mock_store))

        tm.execute_tool("get_course_outline", course_name="MCP")
        tm.execute_tool("search_course_content", query="q")

        assert tm.get_last_sources() == [
            {"text": f"{COURSE_TITLE} - Lesson 1", "link": f"{COURSE_LINK}/lesson1"},
            {"text": COURSE_TITLE, "link": COURSE_LINK},
        ]
        tm.reset_sources()
        assert tm.get_last_sources() == []


# --------------------------------------------------------------------------- #
# Integration tests (real ChromaDB + embeddings in a temp dir)
# --------------------------------------------------------------------------- #
class TestExecuteWithRealStore:
    def test_max_results_is_positive(self):
        assert (
            config.MAX_RESULTS > 0
        ), "MAX_RESULTS=0 makes every content search return nothing"

    def test_content_query_returns_matching_chunk(self, real_store):
        out = CourseSearchTool(real_store).execute(
            query="how do AI apps connect to tools"
        )

        assert "MCP standardizes how AI applications connect" in out
        assert not out.startswith(("Search error", "No relevant content"))

    def test_fuzzy_course_name_resolves(self, real_store):
        tool = CourseSearchTool(real_store)
        out = tool.execute(query="architecture", course_name="MCP")

        assert f"[{COURSE_TITLE}" in out
        assert tool.last_sources and tool.last_sources[0]["link"].startswith(
            COURSE_LINK
        )

    def test_lesson_filter_restricts_results(self, real_store):
        out = CourseSearchTool(real_store).execute(query="MCP", lesson_number=2)

        assert "Lesson 2]" in out
        assert "Lesson 1]" not in out
