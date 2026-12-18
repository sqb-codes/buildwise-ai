import json
import os
import subprocess
import sys
from pathlib import Path

import anyio
import pytest
from mcp import Client, StdioServerParameters

import mcp_server.server as mcp_server_module
from core.tool_executor import execute_tool
from mcp_server.server import create_server
from tools.tools_definition import BUILDWISE_TOOLS

PROJECT_ROOT = Path(__file__).resolve().parent.parent

API_SETTINGS = (
    "ANTHROPIC_KEY",
    "CLAUDE_MODEL",
    "CLAUDE_HAIKU_MODEL",
    "CLAUDE_SONNET_MODEL",
    "CLAUDE_OPUS_MODEL",
)

VALID_CALLS = [
    ("equipment_lookup", {"equipment_tag": "P-204"}),
    ("technical_query_lookup", {"query_id": "TQ-0001"}),
    ("document_search", {"search_query": "ST-033 pressure rating"}),
]


def list_tools():
    async def run():
        async with Client(create_server()) as client:
            return (await client.list_tools()).tools

    return anyio.run(run)


def call_tool(name, arguments):
    async def run():
        async with Client(create_server()) as client:
            return await client.call_tool(name, arguments)

    return anyio.run(run)


def env_without_api_settings():
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in API_SETTINGS and key != "RUN_LIVE_TESTS"
    }
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    return env


@pytest.fixture
def recorded_calls(monkeypatch):
    calls = []

    def fake_execute_tool(tool_name, tool_input):
        calls.append((tool_name, tool_input))
        return {"status": "found", "message": "recorded"}

    monkeypatch.setattr(mcp_server_module, "execute_tool", fake_execute_tool)
    return calls


def test_registers_exactly_the_three_buildwise_tools():
    tools = {tool.name: tool for tool in list_tools()}

    assert set(tools) == {
        "equipment_lookup",
        "technical_query_lookup",
        "document_search",
    }

    for schema in BUILDWISE_TOOLS:
        tool = tools[schema["name"]]
        expected = schema["input_schema"]

        assert tool.input_schema["required"] == expected["required"]
        for argument, prop in expected["properties"].items():
            actual = tool.input_schema["properties"][argument]
            assert actual["type"] == prop["type"]
            assert actual["maxLength"] == prop["maxLength"]
            assert actual["description"] == prop["description"]

        assert tool.annotations.read_only_hint is True
        assert tool.annotations.destructive_hint is False


def test_tool_descriptions_carry_the_safety_notice():
    for tool in list_tools():
        assert "untrusted" in tool.description
        assert "citation" in tool.description
        assert "never invent" in tool.description
        assert "does not modify project documents" in tool.description


@pytest.mark.parametrize(("name", "arguments"), VALID_CALLS)
def test_each_tool_delegates_to_execute_tool(recorded_calls, name, arguments):
    result = call_tool(name, arguments)

    assert recorded_calls == [(name, arguments)]
    assert result.structured_content == {"status": "found", "message": "recorded"}


@pytest.mark.parametrize(("name", "arguments"), VALID_CALLS)
def test_valid_call_returns_the_executor_result(name, arguments):
    expected = execute_tool(name, arguments)
    result = call_tool(name, arguments)

    assert expected["status"] == "found"
    assert result.is_error is False
    assert result.structured_content == expected
    assert json.loads(result.content[0].text) == expected


def test_badly_formatted_tag_returns_invalid_input_not_error():
    result = call_tool("equipment_lookup", {"equipment_tag": "NOT A TAG"})

    assert result.is_error is False
    assert result.structured_content["status"] == "invalid_input"


def test_over_long_argument_reaches_the_handler_length_check():
    result = call_tool("equipment_lookup", {"equipment_tag": "P-" + "2" * 30})

    assert result.structured_content["status"] == "invalid_input"


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"equipment_tag": "   "}, "Tool argument must be a non-empty string."),
        ({"equipment_tag": 204}, "Tool argument must be a non-empty string."),
        ({}, "Invalid arguments for equipment_lookup. Expected: ['equipment_tag']"),
        (
            {"equipment_tag": "P-204", "extra": "x"},
            "Invalid arguments for equipment_lookup. Expected: ['equipment_tag']",
        ),
    ],
)
def test_invalid_arguments_get_the_executor_error(arguments, message):
    result = call_tool("equipment_lookup", arguments)

    assert result.is_error is True
    assert result.structured_content == {"status": "error", "message": message}


def test_invalid_arguments_still_go_through_execute_tool(recorded_calls):
    call_tool("equipment_lookup", {"equipment_tag": "P-204", "extra": "x"})

    assert recorded_calls == [
        ("equipment_lookup", {"equipment_tag": "P-204", "extra": "x"})
    ]


def test_unknown_tool_is_not_executed(recorded_calls):
    result = call_tool("delete_documents", {"path": "documents"})

    assert result.is_error is True
    assert recorded_calls == []


def test_server_initializes_without_claude_api_settings():
    code = (
        "import sys\n"
        "from mcp_server.server import create_server\n"
        "from document_engine import get_document_store\n"
        "create_server()\n"
        "assert get_document_store().chunks\n"
        "assert 'config' not in sys.modules\n"
        "assert 'anthropic' not in sys.modules\n"
        "assert 'core.claude_client' not in sys.modules\n"
        "assert 'core.model_router' not in sys.modules\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        env=env_without_api_settings(),
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert completed.returncode == 0, completed.stderr


def test_stdio_server_answers_without_claude_api_settings():
    # Launches the real entry point; any stray stdout output would corrupt
    # the protocol stream and fail this call.
    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server.server"],
        env=env_without_api_settings(),
        cwd=str(PROJECT_ROOT),
    )

    async def run():
        async with Client(parameters) as client:
            tools = (await client.list_tools()).tools
            result = await client.call_tool(
                "equipment_lookup", {"equipment_tag": "P-204"}
            )
            return tools, result

    tools, result = anyio.run(run)

    assert len(tools) == 3
    assert result.structured_content["status"] == "found"
