"""Tests that AIGenerator calls Claude and dispatches CourseSearchTool correctly."""
import os
from unittest.mock import MagicMock

import pytest

from ai_generator import AIGenerator
from config import config
from search_tools import CourseOutlineTool, CourseSearchTool, ToolManager

from tests.conftest import (
    RETIRED_MODELS, make_response, text_block, thinking_block, tool_use_block,
)


@pytest.fixture
def tool_manager(mock_store):
    tm = ToolManager()
    tm.register_tool(CourseSearchTool(mock_store))
    tm.register_tool(CourseOutlineTool(mock_store))
    return tm


@pytest.fixture
def generator(mock_anthropic):
    return AIGenerator(api_key="test-key", model=config.ANTHROPIC_MODEL)


def _tool_use_then_answer(client, tool_input, answer="MCP connects AI apps to tools."):
    client.messages.create.side_effect = [
        make_response(
            [text_block("Let me search."), tool_use_block("search_course_content", tool_input)],
            stop_reason="tool_use",
        ),
        make_response([text_block(answer)]),
    ]


# --------------------------------------------------------------------------- #
# Tool-calling flow
# --------------------------------------------------------------------------- #
class TestToolCalling:
    def test_first_call_offers_both_tools_with_auto_choice(self, generator, mock_anthropic, tool_manager):
        mock_anthropic.messages.create.return_value = make_response([text_block("hi")])
        generator.generate_response("q", tools=tool_manager.get_tool_definitions(), tool_manager=tool_manager)

        kwargs = mock_anthropic.messages.create.call_args.kwargs
        assert {t["name"] for t in kwargs["tools"]} == {"search_course_content", "get_course_outline"}
        assert kwargs["tool_choice"] == {"type": "auto"}
        assert kwargs["model"] == config.ANTHROPIC_MODEL
        assert kwargs["system"].startswith(AIGenerator.SYSTEM_PROMPT)
        assert kwargs["messages"] == [{"role": "user", "content": "q"}]

    def test_direct_answer_makes_single_call(self, generator, mock_anthropic, tool_manager):
        mock_anthropic.messages.create.return_value = make_response([text_block("Paris")])
        out = generator.generate_response("capital of France?", tools=tool_manager.get_tool_definitions(),
                                          tool_manager=tool_manager)

        assert out == "Paris"
        assert mock_anthropic.messages.create.call_count == 1

    def test_tool_use_dispatches_search_tool_with_model_input(self, generator, mock_anthropic, tool_manager):
        tool_manager.execute_tool = MagicMock(return_value="[MCP - Lesson 1]\nchunk")
        _tool_use_then_answer(mock_anthropic, {"query": "what is MCP", "course_name": "MCP"})

        out = generator.generate_response("q", tools=tool_manager.get_tool_definitions(), tool_manager=tool_manager)

        tool_manager.execute_tool.assert_called_once_with(
            "search_course_content", query="what is MCP", course_name="MCP")
        assert out == "MCP connects AI apps to tools."
        assert mock_anthropic.messages.create.call_count == 2

    def test_follow_up_call_contains_tool_result(self, generator, mock_anthropic, tool_manager):
        tool_manager.execute_tool = MagicMock(return_value="TOOL OUTPUT")
        _tool_use_then_answer(mock_anthropic, {"query": "q"})

        generator.generate_response("q", tools=tool_manager.get_tool_definitions(), tool_manager=tool_manager)

        messages = mock_anthropic.messages.create.call_args_list[1].kwargs["messages"]
        assert [m["role"] for m in messages] == ["user", "assistant", "user"]
        assert messages[2]["content"] == [
            {"type": "tool_result", "tool_use_id": "toolu_01", "content": "TOOL OUTPUT"}
        ]

    def test_follow_up_call_still_declares_tools(self, generator, mock_anthropic, tool_manager):
        """A request whose history holds tool_use/tool_result blocks should declare
        the tools; tool_choice 'none' enforces the one-tool-call limit."""
        tool_manager.execute_tool = MagicMock(return_value="out")
        _tool_use_then_answer(mock_anthropic, {"query": "q"})

        generator.generate_response("q", tools=tool_manager.get_tool_definitions(), tool_manager=tool_manager)

        kwargs = mock_anthropic.messages.create.call_args_list[1].kwargs
        assert kwargs.get("tools"), "follow-up request drops `tools` while sending tool_use blocks"
        assert kwargs.get("tool_choice") == {"type": "none"}

    def test_real_search_tool_output_reaches_claude(self, generator, mock_anthropic, real_store):
        tm = ToolManager()
        tm.register_tool(CourseSearchTool(real_store))
        _tool_use_then_answer(mock_anthropic, {"query": "how do AI apps connect to tools"})

        generator.generate_response("q", tools=tm.get_tool_definitions(), tool_manager=tm)

        result = mock_anthropic.messages.create.call_args_list[1].kwargs["messages"][2]["content"][0]["content"]
        assert "MCP standardizes" in result


# --------------------------------------------------------------------------- #
# Compatibility with current Claude models
# --------------------------------------------------------------------------- #
class TestModelCompatibility:
    def test_configured_model_is_not_retired(self):
        assert config.ANTHROPIC_MODEL not in RETIRED_MODELS, (
            f"{config.ANTHROPIC_MODEL} is retired; every API call returns 404 -> 'Query failed'")

    def test_no_sampling_params(self, generator):
        """Current models (Haiku/Sonnet 5.5, Opus 5.5) reject non-default temperature with a 400."""
        assert "temperature" not in generator.base_params

    def test_answer_extracted_when_thinking_block_comes_first(self, generator, mock_anthropic, tool_manager):
        mock_anthropic.messages.create.return_value = make_response([thinking_block(), text_block("Answer")])
        out = generator.generate_response("q", tools=tool_manager.get_tool_definitions(), tool_manager=tool_manager)

        assert out == "Answer"

    def test_follow_up_answer_extracted_when_thinking_block_comes_first(self, generator, mock_anthropic,
                                                                       tool_manager):
        tool_manager.execute_tool = MagicMock(return_value="out")
        mock_anthropic.messages.create.side_effect = [
            make_response([thinking_block(), tool_use_block("search_course_content", {"query": "q"})],
                          stop_reason="tool_use"),
            make_response([thinking_block(), text_block("Final")]),
        ]
        out = generator.generate_response("q", tools=tool_manager.get_tool_definitions(), tool_manager=tool_manager)

        assert out == "Final"


# --------------------------------------------------------------------------- #
# Live smoke test - opt in with:  uv run pytest -m live
# --------------------------------------------------------------------------- #
@pytest.mark.live
@pytest.mark.skipif(not os.getenv("ANTHROPIC_API_KEY"), reason="ANTHROPIC_API_KEY not set")
def test_live_model_answers():
    gen = AIGenerator(config.ANTHROPIC_API_KEY, config.ANTHROPIC_MODEL)
    assert gen.generate_response("Reply with the single word: pong").strip()
