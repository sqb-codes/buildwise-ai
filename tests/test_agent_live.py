"""
Live integration tests: the real agent, tools and Claude API.

Run with: RUN_LIVE_TESTS=1 pytest -m live
"""

import re

import pytest

import core.buildwise_agent as buildwise_agent
from core.buildwise_agent import BuildWiseAgent
from core.claude_client import ClaudeClient
from prompt_loader import load_system_prompt

pytestmark = pytest.mark.live


@pytest.fixture
def agent_and_calls(monkeypatch):
    calls = []
    original_execute_tool = buildwise_agent.execute_tool

    def spy(tool_name, tool_input):
        calls.append((tool_name, tool_input))
        return original_execute_tool(tool_name=tool_name, tool_input=tool_input)

    monkeypatch.setattr(buildwise_agent, "execute_tool", spy)
    agent = BuildWiseAgent(ClaudeClient(), system_prompt=load_system_prompt())
    return agent, calls


def test_p204_pressure_discrepancy_is_cited_and_escalated(agent_and_calls):
    agent, calls = agent_and_calls

    answer = agent.chat("Does P-204 meet the project discharge pressure requirement?")

    assert ("equipment_lookup", {"equipment_tag": "P-204"}) in calls
    assert re.search(r"\b16\s*bar", answer) and re.search(r"\b20\s*bar", answer)
    assert "OIC-ME-DS-204" in answer and "OIC-ENG-SP-001" in answer
    assert "review" in answer.lower()


def test_st033_rating_is_reported_as_missing(agent_and_calls):
    agent, calls = agent_and_calls

    answer = agent.chat("What is the pressure rating of ST-033?").lower()

    assert any(name == "equipment_lookup" and args["equipment_tag"].upper() == "ST-033" for name, args in calls)
    assert any(phrase in answer for phrase in ("not stated", "missing", "not recorded", "unavailable", "not available"))


def test_technical_query_status_is_retrieved(agent_and_calls):
    agent, calls = agent_and_calls

    answer = agent.chat("What is the status of TQ-0001?")

    assert ("technical_query_lookup", {"query_id": "TQ-0001"}) in calls
    assert "Draft" in answer
