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
6. Stop when the run budget (rounds, seconds, total tokens) is used up.

run() returns a structured RunResult so other code (for example a
multi-agent orchestrator) can inspect the outcome; chat() wraps run() and
returns only the answer text. The tools and the tool executor are
configurable so specialist agents can reuse the same loop.
"""

import json
import logging
import time
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field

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
EMPTY_INPUT_MESSAGE = "Please enter a question."
EMPTY_ANSWER_MESSAGE = "Claude returned no text response."
MAX_ROUNDS_MESSAGE = (
    "The maximum number of tool-use rounds was reached. "
    "Please narrow your question or try again."
)
BUDGET_EXHAUSTED_MESSAGE = (
    "The time or token budget for this question was used up before "
    "an answer was complete. Please narrow your question or try again."
)

DEFAULT_MAX_ROUNDS = 5

ToolExecutor = Callable[..., dict]

# "needs_review" is reserved for a later review step; the loop never sets it.
RunStatus = Literal[
    "completed",
    "needs_review",
    "budget_exhausted",
    "truncated",
    "refused",
    "paused",
    "error",
]

BudgetLimit = Literal["max_rounds", "max_seconds", "max_total_tokens"]


@dataclass(frozen=True)
class RunBudget:
    """
    Limits for one run. None means no limit for seconds or tokens.

    Seconds and tokens are checked before every API call, so one call can
    still overrun them; tokens count every input token (cached or not) plus
    output tokens.
    """

    max_rounds: int = DEFAULT_MAX_ROUNDS
    max_seconds: float | None = None
    max_total_tokens: int | None = None

    def __post_init__(self):
        if self.max_rounds < 1:
            raise ValueError("max_rounds must be at least 1.")
        if self.max_seconds is not None and self.max_seconds <= 0:
            raise ValueError("max_seconds must be greater than 0.")
        if self.max_total_tokens is not None and self.max_total_tokens < 1:
            raise ValueError("max_total_tokens must be at least 1.")


class RunResult(BaseModel):
    """
    Outcome of one agent run.

    answer is always user-safe text: Claude's answer when status is
    "completed", otherwise the fallback message chat() has always returned.
    Only a "completed" run is committed to history.
    """

    model_config = ConfigDict(frozen=True)

    # Set by run() for every run; ties the result to its log summary.
    run_id: str | None = None
    status: RunStatus
    answer: str
    # Number of Messages API calls made.
    rounds: int = 0
    # One entry per executed tool call, across all rounds, in call order:
    # {"tool_use_id", "tool_name", "tool_input", "result"}.
    tool_calls: list[dict] = Field(default_factory=list)
    # All input tokens, including the cache breakdown below.
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    elapsed_s: float = 0.0
    # stop_reason of the last API response; None if no call was made.
    stop_reason: str | None = None
    # Why the run stopped, as a code. For "budget_exhausted" it is the limit
    # reached; for "completed" it is set only when a limit forced the final
    # text-only round. Otherwise the stop reason or the error kind
    # ("empty_input", "empty_answer").
    stop_detail: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.status == "completed"

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


def usage_tokens(usage) -> tuple[int, int, int, int]:
    """
    Return (uncached input, cache creation, cache read, output) tokens.

    The API reports the three input counts separately, so their sum is the
    total input. usage.cache_creation only breaks cache_creation_input_tokens
    down by TTL and is not added again.
    """

    return (
        usage.input_tokens or 0,
        getattr(usage, "cache_creation_input_tokens", None) or 0,
        getattr(usage, "cache_read_input_tokens", None) or 0,
        usage.output_tokens or 0,
    )


class BuildWiseAgent:

    def __init__(
        self,
        claude_client: "ClaudeClient",
        system_prompt: str,
        model: str | None = None,
        max_tool_rounds: int | None = None,
        max_history_turns: int = 10,
        tools: list[dict] | None = None,
        tool_executor: ToolExecutor | None = None,
        budget: RunBudget | None = None,
        clock: Callable[[], float] = time.monotonic
    ):
        if tools is not None and not tools:
            raise ValueError("tools must not be empty; omit it to use the defaults.")

        if budget is not None and max_tool_rounds is not None:
            raise ValueError("Pass max_tool_rounds or budget, not both.")

        self.claude_client = claude_client
        self.system_prompt = system_prompt
        self.model = model
        # max_tool_rounds alone keeps the old behaviour: no time or token limit.
        self.budget = budget if budget is not None else RunBudget(
            max_rounds=max_tool_rounds if max_tool_rounds is not None else DEFAULT_MAX_ROUNDS
        )
        self.clock = clock
        self.max_history_turns = max_history_turns
        self.tools = tools if tools is not None else BUILDWISE_TOOLS
        # Called as tool_executor(tool_name=..., tool_input=...) and must
        # return a dict with a "status" key, like execute_tool().
        self.tool_executor = tool_executor if tool_executor is not None else execute_tool

        # Stores complete Anthropic message content, including
        # tool-use and tool-result blocks.
        self.history = []

    def chat(self, goal: str) -> str:
        """Process a user message and return only the answer text."""

        return self.run(goal).answer

    def run(self, goal: str) -> RunResult:
        """
        Process a user message with optional tool execution.

        Raises RuntimeError on API failure or a malformed tool_use response;
        history is left unchanged in that case.
        """

        run_id = uuid.uuid4().hex
        start = self.clock()

        executed_tools = []
        stop_reason = None
        uncached_tokens = cache_creation_tokens = cache_read_tokens = output_tokens = 0
        # Per-call estimates for the budget check: the slowest call so far
        # and the size of the last call, which the next one will exceed.
        slowest_call_s = 0.0
        last_call_tokens = 0
        rounds = 0

        def build(status: RunStatus, answer: str, stop_detail: str | None) -> RunResult:
            return RunResult(
                run_id=run_id,
                status=status,
                answer=answer,
                rounds=rounds,
                tool_calls=executed_tools,
                input_tokens=uncached_tokens + cache_creation_tokens + cache_read_tokens,
                output_tokens=output_tokens,
                cache_creation_input_tokens=cache_creation_tokens,
                cache_read_input_tokens=cache_read_tokens,
                elapsed_s=self.clock() - start,
                stop_reason=stop_reason,
                stop_detail=stop_detail
            )

        # Every return goes through finish(), so each run logs one summary.
        def finish(status: RunStatus, answer: str, stop_detail: str | None) -> RunResult:
            result = build(status, answer, stop_detail)
            self._log_summary(result)
            return result

        if not goal.strip():
            return finish("error", EMPTY_INPUT_MESSAGE, "empty_input")

        # Work on a temporary copy so incomplete API interactions
        # do not corrupt the saved conversation history.
        messages = self.history.copy()

        messages.append({
            "role": "user",
            "content": goal
        })

        try:
            for round_number in range(self.budget.max_rounds):

                exhausted, budget_final = self._check_budget(
                    elapsed=self.clock() - start,
                    tokens_used=uncached_tokens + cache_creation_tokens
                    + cache_read_tokens + output_tokens,
                    call_seconds=slowest_call_s,
                    call_tokens=last_call_tokens
                )

                if exhausted:
                    logger.warning("Run budget exhausted: %s", exhausted)
                    return finish("budget_exhausted", BUDGET_EXHAUSTED_MESSAGE, exhausted)

                # On the last allowed round Claude must answer in text, so the
                # tool results gathered so far are used instead of discarded.
                # Tools stay defined because the messages contain tool_use blocks.
                # Round 0 is never forced, so max_rounds=1 can still use a tool.
                # A time or token limit that leaves room for one more call also
                # forces this final round.
                is_final_round = (
                    budget_final is not None
                    or 0 < round_number == self.budget.max_rounds - 1
                )
                tool_choice = {"type": "none"} if is_final_round else {"type": "auto"}

                call_start = self.clock()

                # Raises RuntimeError on API failure; history is left untouched.
                response = self.claude_client.create_message(
                    messages=messages,
                    system=self.system_prompt,
                    tools=self.tools,
                    tool_choice=tool_choice,
                    model=self.model,
                    cache_system=True
                )

                slowest_call_s = max(slowest_call_s, self.clock() - call_start)
                uncached, cache_creation, cache_read, output = usage_tokens(response.usage)
                uncached_tokens += uncached
                cache_creation_tokens += cache_creation
                cache_read_tokens += cache_read
                output_tokens += output
                last_call_tokens = uncached + cache_creation + cache_read + output

                logger.debug(
                    "Run %s round %d: stop_reason=%s input_tokens=%s output_tokens=%s",
                    run_id,
                    round_number + 1,
                    response.stop_reason,
                    uncached + cache_creation + cache_read,
                    output
                )

                stop_reason = response.stop_reason
                rounds = round_number + 1

                if response.stop_reason in TRUNCATED_STOP_REASONS:
                    logger.warning("Response truncated: %s", response.stop_reason)
                    if response.stop_reason == "model_context_window_exceeded":
                        return finish("truncated", CONTEXT_EXCEEDED_MESSAGE, stop_reason)
                    return finish("truncated", TRUNCATED_MESSAGE, stop_reason)

                # Neither is a usable final answer, so history is not committed.
                if response.stop_reason == "refusal":
                    logger.warning("Claude refused the request")
                    return finish("refused", REFUSAL_MESSAGE, stop_reason)

                if response.stop_reason == "pause_turn":
                    logger.warning("Claude paused the turn")
                    return finish("paused", PAUSED_MESSAGE, stop_reason)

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
                        return finish("error", EMPTY_ANSWER_MESSAGE, "empty_answer")

                    self.history = self._trim_history(messages)

                    # Names a time or token limit that forced this final round.
                    return finish("completed", answer, budget_final)

                # Execute every tool requested in this response.
                tool_results = []

                for block in response.content:

                    if block.type != "tool_use":
                        continue

                    tool_output = self.tool_executor(
                        tool_name=block.name,
                        tool_input=block.input
                    )

                    executed_tools.append({
                        "tool_use_id": block.id,
                        "tool_name": block.name,
                        "tool_input": block.input,
                        "result": tool_output
                    })

                    # Tool results must reference the original tool-use ID.
                    tool_result = {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(
                            tool_output,
                            ensure_ascii=False
                        )
                    }

                    # Lets Claude tell a failed call apart from an empty finding.
                    if tool_output.get("status") == "error":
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

            logger.warning("Maximum tool rounds (%d) reached", self.budget.max_rounds)

            return finish("budget_exhausted", MAX_ROUNDS_MESSAGE, "max_rounds")

        except BaseException as ex:
            # The exception still propagates; the summary records only its
            # type, never its message. KeyboardInterrupt is a cancelled run.
            stop_detail = "cancelled" if isinstance(ex, KeyboardInterrupt) else "exception"
            self._log_summary(
                build("error", "", stop_detail), error_type=type(ex).__name__
            )
            raise

    def _log_summary(self, result: RunResult, error_type: str | None = None):
        """
        Log one INFO summary for a finished run as a JSON object, also passed
        as extra={"run_summary": ...} for structured handlers.

        Only counts, codes and allowlisted tool names are logged: never the
        goal, answer, tool inputs or tool results.
        """

        known_tools = {tool["name"] for tool in self.tools}

        summary = {
            "event": "agent_run",
            "run_id": result.run_id,
            "status": result.status,
            "stop_detail": result.stop_detail,
            "stop_reason": result.stop_reason,
            "error_type": error_type,
            "model": self.model,
            "rounds": result.rounds,
            "tool_call_count": len(result.tool_calls),
            # Tool names come from Claude, so unexpected ones are not echoed.
            "tool_names": [
                call["tool_name"] if call["tool_name"] in known_tools else "unknown"
                for call in result.tool_calls
            ],
            "tool_error_count": sum(
                1 for call in result.tool_calls
                if isinstance(call["result"], dict) and call["result"].get("status") == "error"
            ),
            # input_tokens already includes the two cache counts below.
            "input_tokens": result.input_tokens,
            "cache_creation_input_tokens": result.cache_creation_input_tokens,
            "cache_read_input_tokens": result.cache_read_input_tokens,
            "output_tokens": result.output_tokens,
            "total_tokens": result.total_tokens,
            "elapsed_s": round(result.elapsed_s, 3),
        }

        logger.info(
            "agent_run_summary %s",
            json.dumps(summary, sort_keys=True),
            extra={"run_summary": summary}
        )

    def _check_budget(
        self,
        elapsed: float,
        tokens_used: int,
        call_seconds: float,
        call_tokens: int
    ) -> tuple[BudgetLimit | None, BudgetLimit | None]:
        """
        Check the time and token limits before an API call.

        Returns (exhausted, final): exhausted names a limit with no room for
        another call, final a limit with room for one call but not two. Each
        call is estimated from the calls made so far, so the first call only
        needs some budget left.
        """

        final = None

        for name, limit, used, per_call in (
            ("max_seconds", self.budget.max_seconds, elapsed, call_seconds),
            ("max_total_tokens", self.budget.max_total_tokens, tokens_used, call_tokens),
        ):
            if limit is None:
                continue

            remaining = limit - used

            if remaining <= 0 or remaining < per_call:
                return name, None

            if final is None and remaining < 2 * per_call:
                final = name

        return None, final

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
