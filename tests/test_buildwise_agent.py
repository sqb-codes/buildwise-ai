"""
Unit tests for the BuildWise tool-use loop with a scripted Claude client.
"""

import json
import logging

import pytest

from conftest import FakeClaudeClient, make_message
from core.buildwise_agent import BuildWiseAgent, RunBudget, RunResult
from tools.tools_definition import BUILDWISE_TOOLS


def make_agent(responses, **kwargs):
    client = FakeClaudeClient(responses)
    return BuildWiseAgent(client, system_prompt="test prompt", **kwargs), client


def test_text_answer_is_returned_and_saved():
    agent, client = make_agent([make_message(["Hello"], "end_turn")])

    assert agent.chat("Hi") == "Hello"
    assert [m["role"] for m in agent.get_history()] == ["user", "assistant"]
    assert client.requests[0]["tools"]
    assert client.requests[0]["system"] == "test prompt"


def test_tool_call_result_is_sent_back_with_matching_id():
    agent, client = make_agent([
        make_message([("toolu_1", "equipment_lookup", {"equipment_tag": "P-204"})], "tool_use"),
        make_message(["P-204 MAWP is 16 bar(g)."], "end_turn"),
    ])

    assert agent.chat("P-204 MAWP?") == "P-204 MAWP is 16 bar(g)."

    tool_message = client.requests[1]["messages"][-1]
    result_block = tool_message["content"][0]

    assert tool_message["role"] == "user"
    assert result_block["tool_use_id"] == "toolu_1"
    assert "is_error" not in result_block
    assert json.loads(result_block["content"])["status"] == "found"
    assert len(agent.get_history()) == 4


def test_parallel_tool_calls_return_results_in_one_message():
    agent, client = make_agent([
        make_message([
            ("toolu_a", "equipment_lookup", {"equipment_tag": "ST-033"}),
            ("toolu_b", "technical_query_lookup", {"query_id": "TQ-0002"}),
        ], "tool_use"),
        make_message(["Done"], "end_turn"),
    ])

    agent.chat("ST-033 status?")

    results = client.requests[1]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["toolu_a", "toolu_b"]


def test_failed_tool_is_flagged_as_error():
    agent, client = make_agent([
        make_message([("toolu_1", "unknown_tool", {})], "tool_use"),
        make_message(["Sorry"], "end_turn"),
    ])

    agent.chat("Do something")

    assert client.requests[1]["messages"][-1]["content"][0]["is_error"] is True


def test_not_found_is_not_flagged_as_error():
    agent, client = make_agent([
        make_message([("toolu_1", "equipment_lookup", {"equipment_tag": "X-999"})], "tool_use"),
        make_message(["Not found"], "end_turn"),
    ])

    agent.chat("X-999?")

    assert "is_error" not in client.requests[1]["messages"][-1]["content"][0]


@pytest.mark.parametrize("stop_reason, expected", [
    ("max_tokens", "cut off"),
    ("model_context_window_exceeded", "/reset"),
])
def test_truncated_response_does_not_save_history(stop_reason, expected):
    agent, _ = make_agent([
        make_message([("toolu_1", "equipment_lookup", {"equipment_tag": "P-2"})], stop_reason)
    ])

    assert expected in agent.chat("P-204?")
    assert agent.get_history() == []


def test_round_limit_does_not_save_history():
    tool_call = make_message([("toolu_1", "equipment_lookup", {"equipment_tag": "P-204"})], "tool_use")
    agent, client = make_agent([tool_call, tool_call], max_tool_rounds=2)

    assert "maximum number of tool-use rounds" in agent.chat("Loop")
    assert len(client.requests) == 2
    assert agent.get_history() == []


def test_api_error_leaves_history_unchanged():
    agent, _ = make_agent([
        make_message(["First"], "end_turn"),
        RuntimeError("Could not connect to the Claude API."),
    ])
    agent.chat("One")
    saved = agent.get_history().copy()

    with pytest.raises(RuntimeError):
        agent.chat("Two")

    assert agent.get_history() == saved


def test_blank_message_makes_no_api_call():
    agent, client = make_agent([])

    assert agent.chat("   ") == "Please enter a question."
    assert client.requests == []


TOOL_CALL = ("toolu_1", "equipment_lookup", {"equipment_tag": "P-204"})


def committed_agent(responses, **kwargs):
    """An agent that already has one committed text turn."""
    agent, client = make_agent([make_message(["First"], "end_turn"), *responses], **kwargs)
    agent.chat("One")
    return agent, client, agent.get_history()


@pytest.mark.parametrize("failure", [
    make_message(["partial"], "max_tokens"),
    RuntimeError("Could not connect to the Claude API."),
])
def test_failure_after_tool_round_keeps_committed_history(failure):
    agent, _, saved = committed_agent([make_message([TOOL_CALL], "tool_use"), failure])

    if isinstance(failure, Exception):
        with pytest.raises(RuntimeError):
            agent.chat("Two")
    else:
        assert "cut off" in agent.chat("Two")

    assert agent.get_history() == saved


def test_tool_use_without_tool_blocks_raises_and_keeps_history():
    agent, _, saved = committed_agent([make_message(["thinking aloud"], "tool_use")])

    with pytest.raises(RuntimeError, match="no tool call"):
        agent.chat("Two")

    assert agent.get_history() == saved


def test_empty_answer_returns_fallback_and_is_not_committed():
    agent, _, saved = committed_agent([make_message([], "end_turn")])

    assert agent.chat("Two") == "Claude returned no text response."
    assert agent.get_history() == saved


def test_final_round_forces_a_text_answer():
    agent, client = make_agent([
        make_message([TOOL_CALL], "tool_use"),
        make_message(["P-204 MAWP is 16 bar(g)."], "end_turn"),
    ], max_tool_rounds=2)

    assert agent.chat("P-204?") == "P-204 MAWP is 16 bar(g)."
    assert client.requests[0]["tool_choice"] == {"type": "auto"}
    assert client.requests[1]["tool_choice"] == {"type": "none"}
    assert client.requests[1]["tools"]
    assert len(agent.get_history()) == 4


def test_single_round_still_allows_a_tool_call():
    agent, client = make_agent([make_message(["Hello"], "end_turn")], max_tool_rounds=1)

    agent.chat("Hi")

    assert client.requests[0]["tool_choice"] == {"type": "auto"}


def test_requests_enable_system_prompt_caching():
    agent, client = make_agent([make_message(["Hello"], "end_turn")])

    agent.chat("Hi")

    assert client.requests[0]["cache_system"] is True


def test_second_turn_sends_first_turn_messages():
    agent, client = make_agent([
        make_message([TOOL_CALL], "tool_use"),
        make_message(["Answer one"], "end_turn"),
        make_message([("toolu_2", "technical_query_lookup", {"query_id": "TQ-0002"})], "tool_use"),
        make_message(["Answer two"], "end_turn"),
    ])

    agent.chat("Turn one")
    assert len(agent.get_history()) == 4
    first_turn = agent.get_history()

    agent.chat("Turn two")

    second_turn_request = client.requests[2]["messages"]
    assert second_turn_request[:4] == first_turn
    assert second_turn_request[4] == {"role": "user", "content": "Turn two"}
    assert len(agent.get_history()) == 8


def test_history_is_trimmed_to_whole_turns():
    responses = []
    for index in range(3):
        responses += [
            make_message([(f"toolu_{index}", "equipment_lookup", {"equipment_tag": "P-204"})], "tool_use"),
            make_message([f"Answer {index}"], "end_turn"),
        ]
    agent, _ = make_agent(responses, max_history_turns=2)

    for index in range(3):
        agent.chat(f"Question {index}")

    history = agent.get_history()
    assert len(history) == 8
    assert history[0] == {"role": "user", "content": "Question 1"}
    # Every tool_result still follows the assistant message holding its tool_use.
    for position, message in enumerate(history):
        if message["role"] == "user" and isinstance(message["content"], list):
            tool_use_ids = {block["id"] for block in history[position - 1]["content"] if block["type"] == "tool_use"}
            assert {block["tool_use_id"] for block in message["content"]} <= tool_use_ids


def test_only_failed_tool_results_are_flagged():
    agent, client = make_agent([
        make_message([TOOL_CALL, ("toolu_2", "unknown_tool", {})], "tool_use"),
        make_message(["Done"], "end_turn"),
    ])

    agent.chat("P-204?")

    found, failed = client.requests[1]["messages"][-1]["content"]
    assert "is_error" not in found
    assert failed["is_error"] is True


@pytest.mark.parametrize("stop_reason, expected", [
    ("refusal", "declined"),
    ("pause_turn", "paused"),
])
def test_refusal_and_pause_are_not_committed(stop_reason, expected):
    agent, _, saved = committed_agent([make_message(["partial"], stop_reason)])

    assert expected in agent.chat("Two")
    assert agent.get_history() == saved


def test_get_history_returns_a_copy():
    agent, _ = make_agent([make_message(["Hello"], "end_turn")])
    agent.chat("Hi")

    agent.get_history().clear()

    assert len(agent.get_history()) == 2


# --- run() and RunResult ---

def test_run_returns_completed_result_with_tool_results():
    agent, _ = make_agent([
        make_message([TOOL_CALL], "tool_use"),
        make_message(["P-204 MAWP is 16 bar(g)."], "end_turn"),
    ])

    result = agent.run("P-204 MAWP?")

    assert isinstance(result, RunResult)
    assert result.status == "completed"
    assert result.succeeded
    assert result.answer == "P-204 MAWP is 16 bar(g)."
    assert result.rounds == 2
    assert result.stop_reason == "end_turn"
    assert result.stop_detail is None
    [call] = result.tool_calls
    assert call["tool_use_id"] == "toolu_1"
    assert call["tool_name"] == "equipment_lookup"
    assert call["tool_input"] == {"equipment_tag": "P-204"}
    assert call["result"]["status"] == "found"
    assert len(agent.get_history()) == 4


def test_run_collects_tool_results_across_rounds_in_order():
    agent, _ = make_agent([
        make_message([TOOL_CALL, ("toolu_2", "unknown_tool", {})], "tool_use"),
        make_message([("toolu_3", "technical_query_lookup", {"query_id": "TQ-0002"})], "tool_use"),
        make_message(["Done"], "end_turn"),
    ])

    result = agent.run("P-204 and TQ-0002?")

    assert [call["tool_use_id"] for call in result.tool_calls] == ["toolu_1", "toolu_2", "toolu_3"]
    assert result.tool_calls[1]["result"]["status"] == "error"
    assert result.rounds == 3


def test_run_blank_message_makes_no_api_call():
    agent, client = make_agent([])

    result = agent.run("  ")

    assert result.model_dump(exclude={"run_id", "elapsed_s"}) == RunResult(
        status="error", answer="Please enter a question.", stop_detail="empty_input"
    ).model_dump(exclude={"run_id", "elapsed_s"})
    assert result.run_id
    assert client.requests == []


@pytest.mark.parametrize("stop_reason, status", [
    ("max_tokens", "truncated"),
    ("model_context_window_exceeded", "truncated"),
    ("refusal", "refused"),
    ("pause_turn", "paused"),
])
def test_run_reports_unusable_stop_reasons(stop_reason, status):
    agent, _, saved = committed_agent([make_message(["partial"], stop_reason)])

    result = agent.run("Two")

    assert result.status == status
    assert not result.succeeded
    assert result.answer == agent_chat_answer(stop_reason)
    assert result.stop_reason == stop_reason
    assert result.stop_detail == stop_reason
    assert result.rounds == 1
    assert agent.get_history() == saved


def agent_chat_answer(stop_reason):
    """What chat() returns for the same response, to prove run() and chat() agree."""
    agent, _ = make_agent([make_message(["partial"], stop_reason)])
    return agent.chat("Two")


def test_run_reports_empty_answer():
    agent, _, saved = committed_agent([make_message([], "end_turn")])

    result = agent.run("Two")

    assert result.status == "error"
    assert result.stop_detail == "empty_answer"
    assert result.answer == "Claude returned no text response."
    assert agent.get_history() == saved


def test_run_reports_round_exhaustion_with_tool_results():
    tool_call = make_message([TOOL_CALL], "tool_use")
    agent, _ = make_agent([tool_call, tool_call], max_tool_rounds=2)

    result = agent.run("Loop")

    assert result.status == "budget_exhausted"
    assert result.stop_detail == "max_rounds"
    assert "maximum number of tool-use rounds" in result.answer
    assert result.rounds == 2
    assert result.stop_reason == "tool_use"
    assert len(result.tool_calls) == 2
    assert agent.get_history() == []


def test_run_raises_on_api_error_and_keeps_history():
    agent, _, saved = committed_agent([RuntimeError("Could not connect to the Claude API.")])

    with pytest.raises(RuntimeError):
        agent.run("Two")

    assert agent.get_history() == saved


def test_chat_returns_run_answer():
    agent, _ = make_agent([make_message(["Hello"], "end_turn")])

    assert agent.chat("Hi") == "Hello"


# --- Configurable tools and tool executor ---

def test_default_tools_and_executor_are_unchanged():
    from core.tool_executor import execute_tool

    agent, client = make_agent([make_message(["Hello"], "end_turn")])
    agent.chat("Hi")

    assert agent.tools is BUILDWISE_TOOLS
    assert agent.tool_executor is execute_tool
    assert client.requests[0]["tools"] == BUILDWISE_TOOLS


def test_custom_tools_are_sent_to_claude():
    tools = [BUILDWISE_TOOLS[0]]
    agent, client = make_agent([make_message(["Hello"], "end_turn")], tools=tools)

    agent.chat("Hi")

    assert client.requests[0]["tools"] == tools


def test_empty_tools_list_is_rejected():
    with pytest.raises(ValueError, match="tools"):
        make_agent([], tools=[])


def test_custom_tool_executor_is_called_and_its_result_sent_back():
    calls = []

    def fake_executor(tool_name, tool_input):
        calls.append((tool_name, tool_input))
        return {"status": "error", "message": "stubbed failure"}

    agent, client = make_agent([
        make_message([TOOL_CALL], "tool_use"),
        make_message(["Done"], "end_turn"),
    ], tool_executor=fake_executor)

    result = agent.run("P-204?")

    assert calls == [("equipment_lookup", {"equipment_tag": "P-204"})]
    block = client.requests[1]["messages"][-1]["content"][0]
    assert json.loads(block["content"]) == {"status": "error", "message": "stubbed failure"}
    assert block["is_error"] is True
    assert result.tool_calls[0]["result"]["message"] == "stubbed failure"


# --- RunBudget, token accounting and time limits ---

def with_usage(message, **usage):
    """Return message with its usage replaced."""
    from anthropic.types import Usage

    return message.model_copy(update={"usage": Usage(**usage)})


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class TimedClaudeClient(FakeClaudeClient):
    """Advances a FakeClock by a fixed number of seconds per API call."""

    def __init__(self, responses, clock, seconds_per_call):
        super().__init__(responses)
        self.clock = clock
        self.seconds_per_call = seconds_per_call

    def create_message(self, **request):
        self.clock.now += self.seconds_per_call
        return super().create_message(**request)


def timed_agent(responses, seconds_per_call, **budget):
    clock = FakeClock()
    client = TimedClaudeClient(responses, clock, seconds_per_call)
    agent = BuildWiseAgent(
        client, system_prompt="test prompt", budget=RunBudget(**budget), clock=clock
    )
    return agent, client


def test_run_result_accumulates_tokens_across_rounds():
    agent, _ = make_agent([
        make_message([TOOL_CALL], "tool_use"),
        make_message(["Done"], "end_turn"),
    ])

    result = agent.run("P-204?")

    assert (result.input_tokens, result.output_tokens) == (20, 10)
    assert result.total_tokens == 30
    assert result.elapsed_s >= 0


def test_cache_usage_is_counted_once():
    from anthropic.types import CacheCreation

    message = with_usage(
        make_message(["Hello"], "end_turn"),
        input_tokens=10,
        output_tokens=5,
        cache_creation_input_tokens=100,
        cache_read_input_tokens=200,
        # A TTL breakdown of cache_creation_input_tokens, not extra tokens.
        cache_creation=CacheCreation(ephemeral_5m_input_tokens=100, ephemeral_1h_input_tokens=0),
    )
    agent, _ = make_agent([message])

    result = agent.run("Hi")

    assert result.input_tokens == 310
    assert result.cache_creation_input_tokens == 100
    assert result.cache_read_input_tokens == 200
    assert result.output_tokens == 5


def test_tokens_are_counted_for_unusable_responses():
    agent, _ = make_agent([make_message(["partial"], "max_tokens")])

    result = agent.run("Hi")

    assert result.status == "truncated"
    assert (result.input_tokens, result.output_tokens) == (10, 5)


def test_token_budget_forces_a_final_text_answer():
    # After the first call 15 of 40 tokens are used: room for one call, not two.
    agent, client = make_agent([
        make_message([TOOL_CALL], "tool_use"),
        make_message(["P-204 MAWP is 16 bar(g)."], "end_turn"),
    ], budget=RunBudget(max_rounds=5, max_total_tokens=40))

    result = agent.run("P-204?")

    assert result.status == "completed"
    assert result.stop_detail == "max_total_tokens"
    assert client.requests[1]["tool_choice"] == {"type": "none"}
    assert len(agent.get_history()) == 4


def test_token_budget_exhausted_stops_before_the_next_call():
    # After the first call only 5 of 20 tokens remain, less than one call.
    agent, client = make_agent([
        make_message([TOOL_CALL], "tool_use"),
    ], budget=RunBudget(max_rounds=5, max_total_tokens=20))

    result = agent.run("P-204?")

    assert result.status == "budget_exhausted"
    assert result.stop_detail == "max_total_tokens"
    assert "budget" in result.answer
    assert len(client.requests) == 1
    assert result.rounds == 1
    assert len(result.tool_calls) == 1
    assert result.total_tokens == 15
    assert agent.get_history() == []


def test_time_budget_forces_a_final_text_answer():
    # 10 s per call and 25 s allowed: after one call there is room for one more.
    agent, client = timed_agent([
        make_message([TOOL_CALL], "tool_use"),
        make_message(["Done"], "end_turn"),
    ], seconds_per_call=10, max_seconds=25)

    result = agent.run("P-204?")

    assert result.status == "completed"
    assert result.stop_detail == "max_seconds"
    assert client.requests[1]["tool_choice"] == {"type": "none"}
    assert result.elapsed_s == 20


def test_time_budget_exhausted_returns_structured_result():
    agent, client = timed_agent([
        make_message([TOOL_CALL], "tool_use"),
    ], seconds_per_call=10, max_seconds=15)

    result = agent.run("P-204?")

    assert result.status == "budget_exhausted"
    assert result.stop_detail == "max_seconds"
    assert result.elapsed_s == 10
    assert len(client.requests) == 1
    assert agent.get_history() == []


def test_unlimited_budget_keeps_tool_rounds_open():
    agent, client = make_agent([
        make_message([TOOL_CALL], "tool_use"),
        make_message([TOOL_CALL], "tool_use"),
        make_message(["Done"], "end_turn"),
    ], budget=RunBudget(max_rounds=5))

    assert agent.run("P-204?").status == "completed"
    assert [request["tool_choice"] for request in client.requests] == [{"type": "auto"}] * 3


def test_max_tool_rounds_alone_sets_only_the_round_limit():
    agent, _ = make_agent([], max_tool_rounds=3)

    assert agent.budget == RunBudget(max_rounds=3)


def test_budget_and_max_tool_rounds_together_are_rejected():
    with pytest.raises(ValueError, match="not both"):
        make_agent([], max_tool_rounds=3, budget=RunBudget())


@pytest.mark.parametrize("kwargs, message", [
    ({"max_rounds": 0}, "max_rounds"),
    ({"max_seconds": 0}, "max_seconds"),
    ({"max_total_tokens": 0}, "max_total_tokens"),
])
def test_invalid_run_budget_is_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        RunBudget(**kwargs)


def test_run_result_is_immutable():
    from pydantic import ValidationError

    result = RunResult(status="completed", answer="Hi")

    with pytest.raises(ValidationError):
        result.status = "error"


@pytest.mark.parametrize("responses, budget", [
    ([make_message(["Hello"], "end_turn")], RunBudget()),
    ([make_message([TOOL_CALL], "tool_use")], RunBudget(max_total_tokens=20)),
    ([make_message(["partial"], "refusal")], RunBudget()),
])
def test_chat_returns_the_run_answer_as_a_string(responses, budget):
    agent, _ = make_agent(list(responses), budget=budget)
    expected = make_agent(list(responses), budget=budget)[0].run("Hi").answer

    answer = agent.chat("Hi")

    assert isinstance(answer, str)
    assert answer == expected


# --- Run telemetry ---

SECRET_GOAL = "Secret goal sk-ant-api03-SHOULD-NOT-LOG"


def summaries(caplog):
    """The INFO run summaries logged by the agent, as dicts."""
    return [
        record.run_summary
        for record in caplog.records
        if record.name == "core.buildwise_agent" and hasattr(record, "run_summary")
    ]


@pytest.fixture
def agent_logs(caplog):
    caplog.set_level(logging.DEBUG, logger="core.buildwise_agent")
    return caplog


def test_each_run_gets_a_unique_run_id(agent_logs):
    agent, _ = make_agent([make_message(["One"], "end_turn"), make_message(["Two"], "end_turn")])

    first, second = agent.run("Hi"), agent.run("Again")

    assert first.run_id and second.run_id and first.run_id != second.run_id
    assert [summary["run_id"] for summary in summaries(agent_logs)] == [first.run_id, second.run_id]


def test_successful_run_logs_one_info_summary(agent_logs):
    agent, _ = make_agent([
        make_message([TOOL_CALL, ("toolu_2", "unknown_tool", {})], "tool_use"),
        make_message(["P-204 MAWP is 16 bar(g)."], "end_turn"),
    ])

    result = agent.run(SECRET_GOAL)

    [summary] = summaries(agent_logs)
    [record] = [r for r in agent_logs.records if hasattr(r, "run_summary")]
    assert record.levelno == logging.INFO
    assert record.getMessage() == "agent_run_summary " + json.dumps(summary, sort_keys=True)
    assert summary == {
        "event": "agent_run",
        "run_id": result.run_id,
        "status": "completed",
        "stop_detail": None,
        "stop_reason": "end_turn",
        "error_type": None,
        "model": None,
        "rounds": 2,
        "tool_call_count": 2,
        "tool_names": ["equipment_lookup", "unknown"],
        "tool_error_count": 1,
        "input_tokens": 20,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "output_tokens": 10,
        "total_tokens": 30,
        "elapsed_s": round(result.elapsed_s, 3),
    }


def test_summary_never_contains_goal_answer_or_tool_content(agent_logs):
    agent, _ = make_agent([
        make_message([TOOL_CALL], "tool_use"),
        make_message(["P-204 MAWP is 16 bar(g)."], "end_turn"),
    ])

    agent.run(SECRET_GOAL)

    info_text = "\n".join(
        record.getMessage() for record in agent_logs.records if record.levelno >= logging.INFO
    )
    for leaked in ("Secret goal", "sk-ant", "16 bar(g)", "P-204", "OIC-"):
        assert leaked not in info_text


def test_debug_details_stay_out_of_the_summary(agent_logs):
    agent, _ = make_agent([make_message(["Hello"], "end_turn")])

    result = agent.run("Hi")

    debug = [r for r in agent_logs.records if r.levelno == logging.DEBUG]
    assert len(debug) == 1 and result.run_id in debug[0].getMessage()
    assert not hasattr(debug[0], "run_summary")
    assert len(summaries(agent_logs)) == 1


def test_summary_counts_cache_tokens_once(agent_logs):
    message = with_usage(
        make_message(["Hello"], "end_turn"),
        input_tokens=10,
        output_tokens=5,
        cache_creation_input_tokens=100,
        cache_read_input_tokens=200,
    )
    agent, _ = make_agent([message])

    agent.run("Hi")

    [summary] = summaries(agent_logs)
    assert summary["input_tokens"] == 310
    assert summary["cache_creation_input_tokens"] == 100
    assert summary["cache_read_input_tokens"] == 200
    assert summary["total_tokens"] == 315


@pytest.mark.parametrize("responses, budget, status, stop_detail", [
    ([make_message([TOOL_CALL], "tool_use")], RunBudget(max_total_tokens=20), "budget_exhausted", "max_total_tokens"),
    ([make_message([TOOL_CALL], "tool_use")], RunBudget(max_rounds=1), "budget_exhausted", "max_rounds"),
    ([make_message(["partial"], "max_tokens")], RunBudget(), "truncated", "max_tokens"),
    ([make_message(["partial"], "refusal")], RunBudget(), "refused", "refusal"),
    ([make_message([], "end_turn")], RunBudget(), "error", "empty_answer"),
])
def test_early_exits_log_one_summary(agent_logs, responses, budget, status, stop_detail):
    agent, _ = make_agent(list(responses), budget=budget)

    result = agent.run("P-204?")

    [summary] = summaries(agent_logs)
    assert (summary["status"], summary["stop_detail"]) == (status, stop_detail)
    assert summary["run_id"] == result.run_id
    assert summary["rounds"] == result.rounds
    assert summary["total_tokens"] == result.total_tokens


def test_blank_input_logs_a_summary_without_api_calls(agent_logs):
    agent, client = make_agent([])

    result = agent.run("   ")

    [summary] = summaries(agent_logs)
    assert summary["status"] == "error"
    assert summary["stop_detail"] == "empty_input"
    assert summary["rounds"] == 0
    assert summary["run_id"] == result.run_id
    assert client.requests == []


def test_api_error_logs_error_summary_and_still_raises(agent_logs):
    agent, _ = make_agent([
        make_message([TOOL_CALL], "tool_use"),
        RuntimeError("Could not connect to the Claude API at /secret/path"),
    ])

    with pytest.raises(RuntimeError):
        agent.run("P-204?")

    [summary] = summaries(agent_logs)
    assert summary["status"] == "error"
    assert summary["stop_detail"] == "exception"
    assert summary["error_type"] == "RuntimeError"
    assert summary["rounds"] == 1
    assert summary["tool_call_count"] == 1
    assert summary["total_tokens"] == 15
    assert "/secret/path" not in agent_logs.text


def test_malformed_tool_use_logs_error_summary(agent_logs):
    agent, _ = make_agent([make_message(["thinking aloud"], "tool_use")])

    with pytest.raises(RuntimeError, match="no tool call"):
        agent.run("P-204?")

    [summary] = summaries(agent_logs)
    assert (summary["status"], summary["stop_detail"]) == ("error", "exception")


class InterruptingClient(FakeClaudeClient):
    def create_message(self, **request):
        raise KeyboardInterrupt


def test_cancelled_run_logs_summary_and_reraises(agent_logs):
    agent = BuildWiseAgent(InterruptingClient([]), system_prompt="test prompt")

    with pytest.raises(KeyboardInterrupt):
        agent.run("P-204?")

    [summary] = summaries(agent_logs)
    assert summary["stop_detail"] == "cancelled"
    assert summary["error_type"] == "KeyboardInterrupt"


def test_summary_is_not_emitted_below_info(caplog):
    caplog.set_level(logging.WARNING, logger="core.buildwise_agent")
    agent, _ = make_agent([make_message(["Hello"], "end_turn")])

    agent.run("Hi")

    assert summaries(caplog) == []
