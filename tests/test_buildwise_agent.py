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


@pytest.mark.parametrize("stop_reason", ["max_tokens", "model_context_window_exceeded"])
def test_truncated_response_does_not_save_history(stop_reason):
    agent, _ = make_agent([
        make_message([("toolu_1", "equipment_lookup", {"equipment_tag": "P-2"})], stop_reason)
    ])

    assert "cut off" in agent.chat("P-204?")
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
