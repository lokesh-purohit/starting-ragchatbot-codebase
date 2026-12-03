"""Tests that AIGenerator calls Claude and dispatches CourseSearchTool correctly."""

import os
from unittest.mock import MagicMock, call

import pytest

from ai_generator import AIGenerator
from config import config
from search_tools import CourseOutlineTool, CourseSearchTool, ToolManager
from tests.conftest import (
    COURSE_TITLE,
    RETIRED_MODELS,
    make_response,
    text_block,
    thinking_block,
    tool_use_block,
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
            [
                text_block("Let me search."),
                tool_use_block("search_course_content", tool_input),
            ],
            stop_reason="tool_use",
        ),
        make_response([text_block(answer)]),
    ]


# --------------------------------------------------------------------------- #
# Tool-calling flow
# --------------------------------------------------------------------------- #
class TestToolCalling:
    def test_first_call_offers_both_tools_with_auto_choice(
        self, generator, mock_anthropic, tool_manager
    ):
        mock_anthropic.messages.create.return_value = make_response([text_block("hi")])
        generator.generate_response(
            "q", tools=tool_manager.get_tool_definitions(), tool_manager=tool_manager
        )

        kwargs = mock_anthropic.messages.create.call_args.kwargs
        assert {t["name"] for t in kwargs["tools"]} == {
            "search_course_content",
            "get_course_outline",
        }
        assert kwargs["tool_choice"] == {"type": "auto"}
        assert kwargs["model"] == config.ANTHROPIC_MODEL
        assert kwargs["system"].startswith(AIGenerator.SYSTEM_PROMPT)
        assert kwargs["messages"] == [{"role": "user", "content": "q"}]

    def test_direct_answer_makes_single_call(
        self, generator, mock_anthropic, tool_manager
    ):
        mock_anthropic.messages.create.return_value = make_response(
            [text_block("Paris")]
        )
        out = generator.generate_response(
            "capital of France?",
            tools=tool_manager.get_tool_definitions(),
            tool_manager=tool_manager,
        )

        assert out == "Paris"
        assert mock_anthropic.messages.create.call_count == 1

    def test_tool_use_dispatches_search_tool_with_model_input(
        self, generator, mock_anthropic, tool_manager
    ):
        tool_manager.execute_tool = MagicMock(return_value="[MCP - Lesson 1]\nchunk")
        _tool_use_then_answer(
            mock_anthropic, {"query": "what is MCP", "course_name": "MCP"}
        )

        out = generator.generate_response(
            "q", tools=tool_manager.get_tool_definitions(), tool_manager=tool_manager
        )

        tool_manager.execute_tool.assert_called_once_with(
            "search_course_content", query="what is MCP", course_name="MCP"
        )
        assert out == "MCP connects AI apps to tools."
        assert mock_anthropic.messages.create.call_count == 2

    def test_follow_up_call_contains_tool_result(
        self, generator, mock_anthropic, tool_manager
    ):
        tool_manager.execute_tool = MagicMock(return_value="TOOL OUTPUT")
        _tool_use_then_answer(mock_anthropic, {"query": "q"})

        generator.generate_response(
            "q", tools=tool_manager.get_tool_definitions(), tool_manager=tool_manager
        )

        messages = mock_anthropic.messages.create.call_args_list[1].kwargs["messages"]
        assert [m["role"] for m in messages] == ["user", "assistant", "user"]
        assert messages[2]["content"] == [
            {"type": "tool_result", "tool_use_id": "toolu_01", "content": "TOOL OUTPUT"}
        ]

    def test_follow_up_call_still_declares_tools(
        self, generator, mock_anthropic, tool_manager
    ):
        """After round 1 Claude may still call a second tool, so the follow-up request
        declares the tools with tool_choice 'auto'."""
        tool_manager.execute_tool = MagicMock(return_value="out")
        _tool_use_then_answer(mock_anthropic, {"query": "q"})

        generator.generate_response(
            "q", tools=tool_manager.get_tool_definitions(), tool_manager=tool_manager
        )

        kwargs = mock_anthropic.messages.create.call_args_list[1].kwargs
        assert kwargs.get(
            "tools"
        ), "follow-up request drops `tools` while sending tool_use blocks"
        assert kwargs.get("tool_choice") == {"type": "auto"}

    def test_real_search_tool_output_reaches_claude(
        self, generator, mock_anthropic, real_store
    ):
        tm = ToolManager()
        tm.register_tool(CourseSearchTool(real_store))
        _tool_use_then_answer(
            mock_anthropic, {"query": "how do AI apps connect to tools"}
        )

        generator.generate_response(
            "q", tools=tm.get_tool_definitions(), tool_manager=tm
        )

        result = mock_anthropic.messages.create.call_args_list[1].kwargs["messages"][2][
            "content"
        ][0]["content"]
        assert "MCP standardizes" in result


# --------------------------------------------------------------------------- #
# Sequential tool rounds (up to 2 per query)
# --------------------------------------------------------------------------- #
def _tool_turn(name, tool_input, id):
    return make_response(
        [tool_use_block(name, tool_input, id=id)], stop_reason="tool_use"
    )


def _calls(client):
    return [c.kwargs for c in client.messages.create.call_args_list]


def _roles(call_kwargs):
    return [m["role"] for m in call_kwargs["messages"]]


class TestSequentialToolRounds:
    def _run(self, generator, tool_manager, query="q"):
        return generator.generate_response(
            query, tools=tool_manager.get_tool_definitions(), tool_manager=tool_manager
        )

    def test_two_rounds_then_forced_final_answer(
        self, generator, mock_anthropic, tool_manager
    ):
        tool_manager.execute_tool = MagicMock(side_effect=["OUTLINE", "SEARCH"])
        mock_anthropic.messages.create.side_effect = [
            _tool_turn("get_course_outline", {"course_name": "X"}, "toolu_01"),
            _tool_turn(
                "search_course_content", {"query": "lesson 4 topic"}, "toolu_02"
            ),
            make_response([text_block("Course Y covers it.")]),
        ]

        out = self._run(generator, tool_manager)

        assert out == "Course Y covers it."
        assert [c["tool_choice"] for c in _calls(mock_anthropic)] == [
            {"type": "auto"},
            {"type": "auto"},
            {"type": "none"},
        ]
        assert tool_manager.execute_tool.call_args_list == [
            call("get_course_outline", course_name="X"),
            call("search_course_content", query="lesson 4 topic"),
        ]

    def test_stops_after_one_round_when_no_more_tools(
        self, generator, mock_anthropic, tool_manager
    ):
        tool_manager.execute_tool = MagicMock(return_value="out")
        _tool_use_then_answer(mock_anthropic, {"query": "q"}, answer="done")

        assert self._run(generator, tool_manager) == "done"
        assert mock_anthropic.messages.create.call_count == 2
        assert tool_manager.execute_tool.call_count == 1

    def test_second_round_sees_first_tool_result(
        self, generator, mock_anthropic, tool_manager
    ):
        tool_manager.execute_tool = MagicMock(side_effect=["ROUND1", "ROUND2"])
        mock_anthropic.messages.create.side_effect = [
            _tool_turn("get_course_outline", {"course_name": "X"}, "toolu_01"),
            _tool_turn("search_course_content", {"query": "t"}, "toolu_02"),
            make_response([text_block("a")]),
        ]

        self._run(generator, tool_manager)

        second = _calls(mock_anthropic)[1]
        assert _roles(second) == ["user", "assistant", "user"]
        assert second["messages"][2]["content"] == [
            {"type": "tool_result", "tool_use_id": "toolu_01", "content": "ROUND1"}
        ]

    def test_final_call_has_full_history(self, generator, mock_anthropic, tool_manager):
        tool_manager.execute_tool = MagicMock(side_effect=["ROUND1", "ROUND2"])
        mock_anthropic.messages.create.side_effect = [
            _tool_turn("get_course_outline", {"course_name": "X"}, "toolu_01"),
            _tool_turn("search_course_content", {"query": "t"}, "toolu_02"),
            make_response([text_block("a")]),
        ]

        self._run(generator, tool_manager, query="original question")

        final = _calls(mock_anthropic)[2]
        assert _roles(final) == ["user", "assistant", "user", "assistant", "user"]
        assert final["messages"][0]["content"] == "original question"
        assert [m["content"][0]["tool_use_id"] for m in final["messages"][2::2]] == [
            "toolu_01",
            "toolu_02",
        ]
        assert final["messages"][4]["content"][0]["content"] == "ROUND2"
        assert final["tools"], "final request must still declare tools"

    def test_never_exceeds_two_tool_rounds(
        self, generator, mock_anthropic, tool_manager
    ):
        tool_manager.execute_tool = MagicMock(return_value="out")
        mock_anthropic.messages.create.side_effect = [
            _tool_turn("search_course_content", {"query": "a"}, "toolu_01"),
            _tool_turn("search_course_content", {"query": "b"}, "toolu_02"),
            make_response([text_block("forced answer")]),
            _tool_turn(
                "search_course_content", {"query": "c"}, "toolu_03"
            ),  # must never be requested
        ]

        out = self._run(generator, tool_manager)

        assert out == "forced answer"
        assert mock_anthropic.messages.create.call_count == 3
        assert tool_manager.execute_tool.call_count == 2
        assert _calls(mock_anthropic)[-1]["tool_choice"] == {"type": "none"}

    def test_tool_exception_sends_is_error_and_synthesizes(
        self, generator, mock_anthropic, tool_manager
    ):
        tool_manager.execute_tool = MagicMock(side_effect=RuntimeError("db down"))
        mock_anthropic.messages.create.side_effect = [
            _tool_turn("search_course_content", {"query": "q"}, "toolu_01"),
            make_response([text_block("Search is unavailable right now.")]),
        ]

        out = self._run(generator, tool_manager)

        assert out == "Search is unavailable right now."
        assert mock_anthropic.messages.create.call_count == 2
        final = _calls(mock_anthropic)[1]
        assert final["tool_choice"] == {"type": "none"}
        result = final["messages"][2]["content"][0]
        assert result["is_error"] is True
        assert result["tool_use_id"] == "toolu_01"
        assert "db down" in result["content"]

    def test_tool_exception_in_round_two_stops(
        self, generator, mock_anthropic, tool_manager
    ):
        tool_manager.execute_tool = MagicMock(side_effect=["ok", RuntimeError("boom")])
        mock_anthropic.messages.create.side_effect = [
            _tool_turn("get_course_outline", {"course_name": "X"}, "toolu_01"),
            _tool_turn("search_course_content", {"query": "t"}, "toolu_02"),
            make_response([text_block("partial answer")]),
        ]

        assert self._run(generator, tool_manager) == "partial answer"
        assert mock_anthropic.messages.create.call_count == 3
        final = _calls(mock_anthropic)[2]
        assert final["tool_choice"] == {"type": "none"}
        assert final["messages"][4]["content"][0]["is_error"] is True

    def test_tool_error_string_continues_to_round_two(
        self, generator, mock_anthropic, tool_manager
    ):
        """Error strings returned by tools are normal results Claude can recover from."""
        tool_manager.execute_tool = MagicMock(
            side_effect=["No course found matching 'Xx'", "OUTLINE"]
        )
        mock_anthropic.messages.create.side_effect = [
            _tool_turn("get_course_outline", {"course_name": "Xx"}, "toolu_01"),
            _tool_turn("get_course_outline", {"course_name": "X"}, "toolu_02"),
            make_response([text_block("outline")]),
        ]

        assert self._run(generator, tool_manager) == "outline"
        assert tool_manager.execute_tool.call_count == 2
        assert "is_error" not in _calls(mock_anthropic)[1]["messages"][2]["content"][0]

    def test_parallel_tool_uses_count_as_one_round(
        self, generator, mock_anthropic, tool_manager
    ):
        tool_manager.execute_tool = MagicMock(side_effect=["A", "B", "C"])
        mock_anthropic.messages.create.side_effect = [
            make_response(
                [
                    tool_use_block(
                        "search_course_content", {"query": "a"}, id="toolu_01"
                    ),
                    tool_use_block(
                        "search_course_content", {"query": "b"}, id="toolu_02"
                    ),
                ],
                stop_reason="tool_use",
            ),
            _tool_turn("search_course_content", {"query": "c"}, "toolu_03"),
            make_response([text_block("compared")]),
        ]

        assert self._run(generator, tool_manager) == "compared"
        assert tool_manager.execute_tool.call_count == 3
        assert _calls(mock_anthropic)[1]["messages"][2]["content"] == [
            {"type": "tool_result", "tool_use_id": "toolu_01", "content": "A"},
            {"type": "tool_result", "tool_use_id": "toolu_02", "content": "B"},
        ]
        assert _calls(mock_anthropic)[1]["tool_choice"] == {"type": "auto"}

    def test_max_tokens_tool_use_not_executed(
        self, generator, mock_anthropic, tool_manager
    ):
        tool_manager.execute_tool = MagicMock()
        mock_anthropic.messages.create.return_value = make_response(
            [text_block("partial"), tool_use_block("search_course_content", {})],
            stop_reason="max_tokens",
        )

        assert self._run(generator, tool_manager) == "partial"
        tool_manager.execute_tool.assert_not_called()
        assert mock_anthropic.messages.create.call_count == 1

    def test_thinking_blocks_preserved_in_history(
        self, generator, mock_anthropic, tool_manager
    ):
        tool_manager.execute_tool = MagicMock(return_value="out")
        first = make_response(
            [
                thinking_block("plan"),
                tool_use_block("search_course_content", {"query": "q"}),
            ],
            stop_reason="tool_use",
        )
        mock_anthropic.messages.create.side_effect = [
            first,
            make_response([text_block("a")]),
        ]

        self._run(generator, tool_manager)

        assistant = _calls(mock_anthropic)[1]["messages"][1]
        assert assistant["content"] == first.content
        assert (
            assistant["content"][0].type == "thinking"
            and assistant["content"][0].signature == "sig"
        )

    def test_outline_then_search_with_real_tools(
        self, generator, mock_anthropic, real_store
    ):
        """The example flow: outline -> lesson title -> content search, with real tools."""
        tm = ToolManager()
        tm.register_tool(CourseSearchTool(real_store))
        tm.register_tool(CourseOutlineTool(real_store))
        mock_anthropic.messages.create.side_effect = [
            _tool_turn("get_course_outline", {"course_name": "MCP"}, "toolu_01"),
            _tool_turn(
                "search_course_content", {"query": "MCP Architecture"}, "toolu_02"
            ),
            make_response([text_block("Lesson 2 covers hosts, clients and servers.")]),
        ]

        out = generator.generate_response(
            "q", tools=tm.get_tool_definitions(), tool_manager=tm
        )

        assert out == "Lesson 2 covers hosts, clients and servers."
        final = _calls(mock_anthropic)[2]["messages"]
        assert "Lesson 2: MCP Architecture" in final[2]["content"][0]["content"]
        assert "hosts, clients and servers" in final[4]["content"][0]["content"]
        source_texts = [s["text"] for s in tm.get_last_sources()]
        assert COURSE_TITLE in source_texts, "outline source dropped"
        assert any(
            t.startswith(f"{COURSE_TITLE} - Lesson") for t in source_texts
        ), "search sources dropped"

    def test_system_prompt_allows_two_sequential_calls(self):
        assert "One tool call per query maximum" not in AIGenerator.SYSTEM_PROMPT
        assert "Up to 2 sequential tool calls" in AIGenerator.SYSTEM_PROMPT


# --------------------------------------------------------------------------- #
# Compatibility with current Claude models
# --------------------------------------------------------------------------- #
class TestModelCompatibility:
    def test_configured_model_is_not_retired(self):
        assert (
            config.ANTHROPIC_MODEL not in RETIRED_MODELS
        ), f"{config.ANTHROPIC_MODEL} is retired; every API call returns 404 -> 'Query failed'"

    def test_no_sampling_params(self, generator):
        """Current models (Haiku/Sonnet 5.5, Opus 5.5) reject non-default temperature with a 400."""
        assert "temperature" not in generator.base_params

    def test_answer_extracted_when_thinking_block_comes_first(
        self, generator, mock_anthropic, tool_manager
    ):
        mock_anthropic.messages.create.return_value = make_response(
            [thinking_block(), text_block("Answer")]
        )
        out = generator.generate_response(
            "q", tools=tool_manager.get_tool_definitions(), tool_manager=tool_manager
        )

        assert out == "Answer"

    def test_follow_up_answer_extracted_when_thinking_block_comes_first(
        self, generator, mock_anthropic, tool_manager
    ):
        tool_manager.execute_tool = MagicMock(return_value="out")
        mock_anthropic.messages.create.side_effect = [
            make_response(
                [
                    thinking_block(),
                    tool_use_block("search_course_content", {"query": "q"}),
                ],
                stop_reason="tool_use",
            ),
            make_response([thinking_block(), text_block("Final")]),
        ]
        out = generator.generate_response(
            "q", tools=tool_manager.get_tool_definitions(), tool_manager=tool_manager
        )

        assert out == "Final"


# --------------------------------------------------------------------------- #
# Live smoke test - opt in with:  uv run pytest -m live
# --------------------------------------------------------------------------- #
@pytest.mark.live
@pytest.mark.skipif(
    not os.getenv("ANTHROPIC_API_KEY"), reason="ANTHROPIC_API_KEY not set"
)
def test_live_model_answers():
    gen = AIGenerator(config.ANTHROPIC_API_KEY, config.ANTHROPIC_MODEL)
    assert gen.generate_response("Reply with the single word: pong").strip()
