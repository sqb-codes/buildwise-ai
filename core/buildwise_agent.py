"""
BuildWise AI - Tool-Calling Agent

A hand-built agent loop (no LangChain or LangGraph) that coordinates the
Claude API, the tool definitions, Python tool execution and the
conversation history:

1. Send the user's question to Claude.
2. Inspect Claude's response.
3. If Claude requests one or more tools, execute them.
4. Send the assistant response and the tool results back to Claude.
5. Repeat until Claude produces a final answer.
6. Stop after a configured number of tool-use rounds.
"""

import json
import logging
from typing import TYPE_CHECKING

from tools.tools_definition import BUILDWISE_TOOLS
from core.tool_executor import execute_tool

if TYPE_CHECKING:
    # Imported for typing only: claude_client imports config, which
    # requires API settings at import time.
    from core.claude_client import ClaudeClient

logger = logging.getLogger(__name__)

# The response was cut off, so any text or tool call in it is incomplete.
TRUNCATED_STOP_REASONS = {"max_tokens", "model_context_window_exceeded"}

TRUNCATED_MESSAGE = (
    "The response was cut off before it was complete. "
    "Please narrow your question or try again."
)
CONTEXT_EXCEEDED_MESSAGE = (
    "The conversation is too long for the model's context window. "
    "Type /reset to start a new conversation and try again."
)
REFUSAL_MESSAGE = (
    "Claude declined to answer this request. "
    "Please rephrase your question."
)
PAUSED_MESSAGE = (
    "Claude paused before finishing the answer. Please try again."
)


class BuildWiseAgent:

    def __init__(
        self,
        claude_client: "ClaudeClient",
        system_prompt: str,
        model: str | None = None,
        max_tool_rounds: int = 5,
        max_history_turns: int = 10
    ):
        self.claude_client = claude_client
        self.system_prompt = system_prompt
        self.model = model
        self.max_tool_rounds = max_tool_rounds
        self.max_history_turns = max_history_turns

        # Stores complete Anthropic message content, including
        # tool-use and tool-result blocks.
        self.history = []

    def chat(self, user_message: str) -> str:
        """Process a user message with optional tool execution."""

        if not user_message.strip():
            return "Please enter a question."

        # Work on a temporary copy so incomplete API interactions
        # do not corrupt the saved conversation history.
        messages = self.history.copy()

        messages.append({
            "role": "user",
            "content": user_message
        })

        for round_number in range(self.max_tool_rounds):

            # On the last allowed round Claude must answer in text, so the
            # tool results gathered so far are used instead of discarded.
            # Tools stay defined because the messages contain tool_use blocks.
            # Round 0 is never forced, so max_tool_rounds=1 can still use a tool.
            is_final_round = 0 < round_number == self.max_tool_rounds - 1
            tool_choice = {"type": "none"} if is_final_round else {"type": "auto"}

            # Raises RuntimeError on API failure; history is left untouched.
            response = self.claude_client.create_message(
                messages=messages,
                system=self.system_prompt,
                tools=BUILDWISE_TOOLS,
                tool_choice=tool_choice,
                model=self.model,
                cache_system=True
            )

            logger.debug(
                "Round %d: stop_reason=%s input_tokens=%s output_tokens=%s",
                round_number + 1,
                response.stop_reason,
                response.usage.input_tokens,
                response.usage.output_tokens
            )

            if response.stop_reason in TRUNCATED_STOP_REASONS:
                logger.warning("Response truncated: %s", response.stop_reason)
                if response.stop_reason == "model_context_window_exceeded":
                    return CONTEXT_EXCEEDED_MESSAGE
                return TRUNCATED_MESSAGE

            # Neither is a usable final answer, so history is not committed.
            if response.stop_reason == "refusal":
                logger.warning("Claude refused the request")
                return REFUSAL_MESSAGE

            if response.stop_reason == "pause_turn":
                logger.warning("Claude paused the turn")
                return PAUSED_MESSAGE

            # Convert SDK content blocks to API-compatible dictionaries.
            assistant_content = [
                block.model_dump(exclude_none=True)
                for block in response.content
            ]

            # Preserve Claude's complete response.
            messages.append({
                "role": "assistant",
                "content": assistant_content
            })

            # If Claude does not request a tool, return its answer.
            if response.stop_reason != "tool_use":

                answer = "\n".join(
                    block.text
                    for block in response.content
                    if block.type == "text"
                )

                if not answer:
                    # An empty assistant turn would be rejected by the API on
                    # the next request, so it is not committed.
                    return "Claude returned no text response."

                self.history = self._trim_history(messages)

                return answer

            # Execute every tool requested in this response.
            tool_results = []

            for block in response.content:

                if block.type != "tool_use":
                    continue

                result = execute_tool(
                    tool_name=block.name,
                    tool_input=block.input
                )

                # Tool results must reference the original tool-use ID.
                tool_result = {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps(
                        result,
                        ensure_ascii=False
                    )
                }

                # Lets Claude tell a failed call apart from an empty finding.
                if result.get("status") == "error":
                    tool_result["is_error"] = True

                tool_results.append(tool_result)

            # Send all results together in one user message.
            if not tool_results:
                raise RuntimeError(
                    "Claude requested tool use but no tool call was found."
                )

            messages.append({
                "role": "user",
                "content": tool_results
            })

        logger.warning("Maximum tool rounds (%d) reached", self.max_tool_rounds)

        return (
            "The maximum number of tool-use rounds was reached. "
            "Please narrow your question or try again."
        )

    def _trim_history(self, messages: list[dict]) -> list[dict]:
        """
        Keep only the most recent max_history_turns user turns.

        A turn starts at a user message with plain text content; tool results
        are user messages with list content, so cutting at a turn start never
        separates a tool_use block from its tool_result.
        """

        turn_starts = [
            index
            for index, message in enumerate(messages)
            if message["role"] == "user" and isinstance(message["content"], str)
        ]

        if len(turn_starts) <= self.max_history_turns:
            return messages

        return messages[turn_starts[-self.max_history_turns]:]

    def clear_history(self):
        """Clear the current conversation."""

        self.history = []

    def get_history(self) -> list[dict]:
        """Return a copy of the current conversation history."""

        return list(self.history)
