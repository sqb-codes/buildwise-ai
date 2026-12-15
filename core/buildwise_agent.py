"""
1. Send the user's instructions to claude
2. Inspect claude's response
3. If Claude requests one or more tool, execute them
4. Send the original assistant response and tool results back to Claude
5. Repeat until Claude produces final answer
6. Stop after a configured number of tool-user rounds
"""

"""
BuildWise AI - Tool-Calling Agent

Coordinates:
- Claude API
- Tool definitions
- Python tool execution
- Conversation history

This is a hand-built agent loop. We are not using LangChain
or LangGraph for this exercise.
"""

import json
import logging

from tools.tools_definition import BUILDWISE_TOOLS
from core.tool_executor import execute_tool

logger = logging.getLogger(__name__)

# The response was cut off, so any text or tool call in it is incomplete.
TRUNCATED_STOP_REASONS = {"max_tokens", "model_context_window_exceeded"}


class BuildWiseAgent:

    def __init__(
        self,
        claude_client,
        system_prompt: str,
        model: str | None = None,
        max_tool_rounds: int = 5
    ):
        self.claude_client = claude_client
        self.system_prompt = system_prompt
        self.model = model
        self.max_tool_rounds = max_tool_rounds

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

            # Raises RuntimeError on API failure; history is left untouched.
            response = self.claude_client.create_message(
                messages=messages,
                system=self.system_prompt,
                tools=BUILDWISE_TOOLS,
                tool_choice={"type": "auto"},
                model=self.model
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
                return (
                    "The response was cut off before it was complete. "
                    "Please narrow your question or try again."
                )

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

                self.history = messages

                return answer or (
                    "Claude returned no text response."
                )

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

    def clear_history(self):
        """Clear the current conversation."""

        self.history = []

    def get_history(self):
        """Return the current conversation history."""

        return self.history