"""
Unit tests for the BuildWise tool-use loop with a scripted Claude client.
"""

import json

import pytest

from conftest import FakeClaudeClient, make_message
from core.buildwise_agent import BuildWiseAgent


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
