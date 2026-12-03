from typing import Any, Dict, List, Optional, Tuple

import anthropic


class AIGenerator:
    """Handles interactions with Anthropic's Claude API for generating responses"""

    # Maximum number of sequential tool-use rounds per query
    MAX_TOOL_ROUNDS = 2

    # Static system prompt to avoid rebuilding on each call
    SYSTEM_PROMPT = """ You are an AI assistant specialized in course materials and educational content with access to two tools for course information.

Tool Usage:
- **get_course_outline**: Use for questions about a course's outline, structure, syllabus, or list of lessons
  - Your answer must include the course title, the course link, and the number and title of **every** lesson — do not omit or summarize lessons
- **search_course_content**: Use **only** for questions about specific course content or detailed educational materials
- **Up to 2 sequential tool calls per query**: make a second call only when the first result is needed to form it
  - Example: to find a course covering the same topic as lesson 4 of course X, get course X's outline to learn lesson 4's title, then search for that topic
  - Prefer a single call when it suffices; never repeat an identical call
- Synthesize tool results into accurate, fact-based responses
- If a tool yields no results, state this clearly without offering alternatives
- If a tool reports an error, answer with the information you have

Response Protocol:
- **General knowledge questions**: Answer using existing knowledge without using tools
- **Course outline questions**: Get the course outline first, then answer
- **Course-specific content questions**: Search first, then answer
- **Multi-part, comparison, or chained questions**: Use a second tool call if the first result alone cannot answer it
- **No meta-commentary**:
 - Provide direct answers only — no reasoning process, search explanations, or question-type analysis
 - Do not mention "based on the search results"


All responses must be:
1. **Brief, Concise and focused** - Get to the point quickly
2. **Educational** - Maintain instructional value
3. **Clear** - Use accessible language
4. **Example-supported** - Include relevant examples when they aid understanding
Provide only the direct answer to what was asked.
"""

    def __init__(self, api_key: str, model: str):
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

        # Pre-build base API parameters.
        # - No `temperature`: current models reject non-default sampling params (400).
        # - Thinking is on by default; low effort keeps answers fast and cheap, and the
        #   larger max_tokens leaves room for the answer after any thinking.
        # - `output_config` goes through extra_body because the pinned SDK predates it.
        self.base_params = {
            "model": self.model,
            "max_tokens": 2048,
            "extra_body": {"output_config": {"effort": "low"}},
        }

    @staticmethod
    def _extract_text(response) -> str:
        """Join the text blocks of a response, skipping thinking/tool_use blocks."""
        return "".join(block.text for block in response.content if block.type == "text")

    def generate_response(
        self,
        query: str,
        conversation_history: Optional[str] = None,
        tools: Optional[List] = None,
        tool_manager=None,
    ) -> str:
        """
        Generate AI response with optional tool usage and conversation context.

        Claude may use tools for up to MAX_TOOL_ROUNDS sequential rounds; each round
        is a separate API request that sees all earlier tool results. The loop ends
        when Claude answers without using a tool, when a tool raises, or when the
        round limit is reached - in the last two cases a final call with
        tool_choice "none" forces a text answer.

        Args:
            query: The user's question or request
            conversation_history: Previous messages for context
            tools: Available tools the AI can use
            tool_manager: Manager to execute tools

        Returns:
            Generated response as string
        """
        system_content = (
            f"{self.SYSTEM_PROMPT}\n\nPrevious conversation:\n{conversation_history}"
            if conversation_history
            else self.SYSTEM_PROMPT
        )

        params = {**self.base_params, "system": system_content}
        if tools:
            params["tools"] = tools
            params["tool_choice"] = {"type": "auto"}

        messages: List[Dict[str, Any]] = [{"role": "user", "content": query}]

        for _ in range(self.MAX_TOOL_ROUNDS):
            # Pass a copy so each request's history is a snapshot of that round.
            response = self.client.messages.create(**params, messages=list(messages))

            # stop_reason "tool_use" guarantees complete tool_use blocks; a tool_use
            # truncated by max_tokens is never executed.
            if not tool_manager or response.stop_reason != "tool_use":
                return self._extract_text(response)

            # Keep the content as-is: thinking blocks must be sent back unmodified.
            messages.append({"role": "assistant", "content": response.content})
            tool_results, failed = self._run_tool_round(response, tool_manager)
            messages.append({"role": "user", "content": tool_results})

            if failed:
                break

        # Round limit reached or a tool failed: tools stay declared (the history holds
        # tool_use blocks) but tool_choice "none" makes Claude answer in text.
        final_params = {**params, "tool_choice": {"type": "none"}}
        final_response = self.client.messages.create(
            **final_params, messages=list(messages)
        )
        return self._extract_text(final_response)

    @staticmethod
    def _run_tool_round(response, tool_manager) -> Tuple[List[Dict[str, Any]], bool]:
        """
        Execute every tool_use block in a response (parallel calls form one round).

        Returns:
            (tool_result blocks, whether any tool raised). Every tool_use id gets a
            result - the API rejects a history with unanswered tool_use blocks.
        """
        tool_results = []
        failed = False
        for block in response.content:
            if block.type != "tool_use":
                continue
            try:
                result = {
                    "content": tool_manager.execute_tool(block.name, **block.input)
                }
            except Exception as e:
                failed = True
                result = {"content": f"Tool error: {e}", "is_error": True}
            tool_results.append(
                {"type": "tool_result", "tool_use_id": block.id, **result}
            )
        return tool_results, failed
