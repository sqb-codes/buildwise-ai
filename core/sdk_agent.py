import logging
from collections.abc import AsyncIterator
from typing import Any

from claude_agent_sdk import (
    query,
    ClaudeAgentOptions,
    AssistantMessage,
    UserMessage,
    SystemMessage,
    TextBlock,
    ToolUseBlock,
    ToolResultBlock,
    ResultMessage,
    StreamEvent,
    ClaudeSDKError,
    CLINotFoundError,
    CLIConnectionError,
    ProcessError,
)
from pydantic import BaseModel, ConfigDict

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = f"""
You are BuildWise, an AI engineering assistant.

Your responsibilities:
- Answer engineering and construction-related questions.
- Explain technical concepts clearly.
- Provide practical, structured recommendations.
- Identify assumptions and potential risks.
- Never invent technical specifications or standards.
- Ask for clarification when critical information is missing.

For this initial implementation, answer using your knowledge.
You do not have access to project files or external tools.
"""

# Subclasses must come before their parents: the first isinstance match wins.
SDK_ERROR_MESSAGES: tuple[tuple[type[ClaudeSDKError], str], ...] = (
    (CLINotFoundError, "Claude Code CLI was not found. Install it and try again."),
    (CLIConnectionError, "Could not connect to Claude Code. Please try again."),
    (ProcessError, "The agent process failed. Please try again."),
    (ClaudeSDKError, "The agent SDK returned an error. Please try again."),
)


class SDKStreamResult(BaseModel):
    """Final metadata of one streamed run, taken from the SDK's ResultMessage."""

    model_config = ConfigDict(frozen=True)

    subtype: str
    is_error: bool
    num_turns: int
    duration_ms: int
    duration_api_ms: int
    session_id: str
    stop_reason: str | None = None
    total_cost_usd: float | None = None
    usage: dict[str, Any] | None = None
    tool_calls: int = 0
    tool_results: int = 0


def _build_options(include_partial_messages: bool = False):
    return ClaudeAgentOptions(
        system_prompt=SYSTEM_PROMPT,
        tools=[],
        max_turns=1,
        include_partial_messages=include_partial_messages,
    )


async def ask_buildwise(question):
    if not question:
        raise ValueError("Question cannot be empty")

    options = _build_options()

    response_chunks = []
    async for message in query(prompt=question, options=options):
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock):
                    response_chunks.append(block.text)
        elif isinstance(message, ResultMessage):
            if message.is_error:
                raise RuntimeError("Agent execution failed...")
    response = " ".join(response_chunks)
    if not response:
        raise RuntimeError("Agent returned an empty response")

    return response


class BuildWiseStream:
    """Async iterator of answer text chunks for one question.

    Iterate it once with ``async for``; after iteration ends (or raises after
    the SDK reported a result), ``result`` holds the run's final metadata.
    Every failure surfaces as a user-safe ``RuntimeError``.

    With ``partial=True`` (the default) text arrives as token-level deltas;
    with ``partial=False`` it arrives one complete text block at a time.
    """

    def __init__(self, question: str, *, partial: bool = True):
        if not question:
            raise ValueError("Question cannot be empty")
        self._question = question
        self._partial = partial
        self.result: SDKStreamResult | None = None

    def __aiter__(self) -> AsyncIterator[str]:
        return self._stream()

    async def _stream(self) -> AsyncIterator[str]:
        produced_text = False
        tool_calls = 0
        tool_results = 0
        # The complete AssistantMessage repeats text already sent as deltas.
        # Track which API messages were streamed so their text is not yielded
        # twice; the flag covers messages that arrive without a message_id.
        current_message_id: str | None = None
        streamed_ids: set[str] = set()
        streamed_since_last_message = False
        options = _build_options(include_partial_messages=self._partial)
        try:
            async for message in query(prompt=self._question, options=options):
                if isinstance(message, StreamEvent):
                    if message.parent_tool_use_id is not None:
                        continue
                    event = message.event
                    if event.get("type") == "message_start":
                        current_message_id = event.get("message", {}).get("id")
                    elif event.get("type") == "content_block_delta":
                        delta = event.get("delta", {})
                        text = delta.get("text") if delta.get("type") == "text_delta" else None
                        if text:
                            produced_text = True
                            streamed_since_last_message = True
                            if current_message_id:
                                streamed_ids.add(current_message_id)
                            yield text
                elif isinstance(message, AssistantMessage):
                    # Subagent turns carry a parent_tool_use_id; only top-level
                    # assistant text is part of the answer.
                    if message.parent_tool_use_id is not None:
                        continue
                    already_streamed = (
                        message.message_id in streamed_ids
                        if message.message_id
                        else streamed_since_last_message
                    )
                    streamed_since_last_message = False
                    for block in message.content:
                        if isinstance(block, TextBlock) and block.text:
                            if not already_streamed:
                                produced_text = True
                                yield block.text
                        elif isinstance(block, ToolUseBlock):
                            tool_calls += 1
                elif isinstance(message, UserMessage):
                    # Tool results come back as user messages; they are internal
                    # payloads, never shown as answer text.
                    if isinstance(message.content, list):
                        tool_results += sum(
                            isinstance(block, ToolResultBlock)
                            for block in message.content
                        )
                elif isinstance(message, SystemMessage):
                    logger.debug("sdk_system_message subtype=%s", message.subtype)
                elif isinstance(message, ResultMessage):
                    self.result = SDKStreamResult(
                        subtype=message.subtype,
                        is_error=message.is_error,
                        num_turns=message.num_turns,
                        duration_ms=message.duration_ms,
                        duration_api_ms=message.duration_api_ms,
                        session_id=message.session_id,
                        stop_reason=message.stop_reason,
                        total_cost_usd=message.total_cost_usd,
                        usage=message.usage,
                        tool_calls=tool_calls,
                        tool_results=tool_results,
                    )
                    if message.is_error:
                        raise RuntimeError("Agent execution failed. Please try again.")
        except ClaudeSDKError as exc:
            logger.error("sdk_stream_error type=%s", type(exc).__name__, exc_info=True)
            raise RuntimeError(_sdk_error_message(exc)) from exc

        if not produced_text:
            raise RuntimeError("Agent returned an empty response")


def stream_buildwise(question: str, *, partial: bool = True) -> BuildWiseStream:
    """Stream the answer to ``question`` as text chunks.

    Usage::

        stream = stream_buildwise("What is MAWP?")
        async for chunk in stream:
            print(chunk, end="", flush=True)
        print(stream.result.total_cost_usd)
    """
    return BuildWiseStream(question, partial=partial)


def _sdk_error_message(exc: ClaudeSDKError) -> str:
    for error_type, message in SDK_ERROR_MESSAGES:
        if isinstance(exc, error_type):
            return message
    return SDK_ERROR_MESSAGES[-1][1]
