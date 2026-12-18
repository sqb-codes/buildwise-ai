"""
Unit tests for the tool allowlist and argument validation.
"""

import inspect
import logging

import pytest

from core import tool_executor
from conftest import FakeClaudeClient, make_message
from core.buildwise_agent import BuildWiseAgent
from core.tool_executor import (
    DEFAULT_REGISTRY,
    REQUIRED_ARGUMENTS,
    TOOL_HANDLERS,
    ToolRegistry,
    check_tool_registry,
    execute_tool,
)
from tools.tools_definition import BUILDWISE_TOOLS


def test_handlers_and_schemas_stay_in_sync():
    assert set(TOOL_HANDLERS) == {tool["name"] for tool in BUILDWISE_TOOLS}
    assert REQUIRED_ARGUMENTS == {
        "equipment_lookup": {"equipment_tag"},
        "technical_query_lookup": {"query_id"},
        "document_search": {"search_query"}
    }


def test_executes_registered_tool():
    assert execute_tool("equipment_lookup", {"equipment_tag": "V-118"})["status"] == "found"


def test_rejects_unknown_tool():
    result = execute_tool("delete_documents", {"path": "/"})

    assert result["status"] == "error"
    assert "not registered" in result["message"]


def test_rejects_invalid_arguments():
    cases = [
        ["P-204"],
        {},
        {"equipment_tag": "P-204", "extra": "x"},
        {"wrong_name": "P-204"},
        {"equipment_tag": "   "},
        {"equipment_tag": 204},
    ]

    for tool_input in cases:
        assert execute_tool("equipment_lookup", tool_input)["status"] == "error", tool_input


def test_handler_exception_returns_generic_error(monkeypatch, caplog):
    def broken_handler(equipment_tag):
        raise OSError("/secret/path is unreadable")

    monkeypatch.setitem(tool_executor.TOOL_HANDLERS, "equipment_lookup", broken_handler)

    result = execute_tool("equipment_lookup", {"equipment_tag": "P-204"})

    assert result == {"status": "error", "message": "The requested tool could not be executed."}
    assert "/secret/path" in caplog.text


def test_non_dict_result_is_rejected(monkeypatch):
    monkeypatch.setitem(tool_executor.TOOL_HANDLERS, "equipment_lookup", lambda equipment_tag: "text")

    assert execute_tool("equipment_lookup", {"equipment_tag": "P-204"})["status"] == "error"


VALID_INPUTS = {
    "equipment_lookup": {"equipment_tag": "P-204"},
    "technical_query_lookup": {"query_id": "TQ-0002"},
    "document_search": {"search_query": "MAWP"},
}


def invalid_inputs(tool_name):
    (key, value), = VALID_INPUTS[tool_name].items()
    return [
        None,
        {},
        {key: value, "extra": "x"},
        {"wrong_name": value},
        {key: ""},
        {key: "   "},
        {key: 204},
        {key: None},
    ]


@pytest.mark.parametrize("tool_name", sorted(VALID_INPUTS))
def test_rejects_invalid_arguments_for_every_tool(tool_name):
    assert set(VALID_INPUTS) == set(TOOL_HANDLERS)

    for tool_input in invalid_inputs(tool_name):
        assert execute_tool(tool_name, tool_input)["status"] == "error", tool_input


def test_none_input_gets_a_clear_error():
    assert execute_tool("equipment_lookup", None) == {
        "status": "error",
        "message": "Tool input must be a JSON object."
    }


def test_registry_check_rejects_drift():
    check_tool_registry(TOOL_HANDLERS, REQUIRED_ARGUMENTS)

    with pytest.raises(RuntimeError, match="out of sync.*document_search"):
        check_tool_registry(
            TOOL_HANDLERS,
            {name: args for name, args in REQUIRED_ARGUMENTS.items() if name != "document_search"}
        )


@pytest.mark.parametrize("tool_name", sorted(TOOL_HANDLERS))
def test_handler_signatures_match_schema_required(tool_name):
    parameters = set(inspect.signature(TOOL_HANDLERS[tool_name]).parameters)

    assert parameters == REQUIRED_ARGUMENTS[tool_name]


def test_info_log_caps_tool_input_at_200_characters(monkeypatch, caplog):
    monkeypatch.setitem(
        tool_executor.TOOL_HANDLERS, "document_search", lambda search_query: {"status": "found"}
    )
    long_query = "x" * 500

    with caplog.at_level(logging.INFO, logger="core.tool_executor"):
        execute_tool("document_search", {"search_query": long_query})

    message = caplog.records[-1].getMessage()
    assert str({"search_query": long_query})[:200] in message
    assert "x" * 300 not in message


# --- ToolRegistry ---

ECHO_SCHEMA = {
    "name": "echo",
    "description": "Echo the text back.",
    "input_schema": {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"]
    }
}


def echo(text):
    return {"status": "found", "text": text}


@pytest.fixture
def echo_registry():
    return ToolRegistry([ECHO_SCHEMA], {"echo": echo})


def test_default_registry_backs_module_level_names():
    assert DEFAULT_REGISTRY.tools == BUILDWISE_TOOLS
    assert TOOL_HANDLERS is DEFAULT_REGISTRY.handlers
    assert REQUIRED_ARGUMENTS is DEFAULT_REGISTRY.required_arguments


def test_execute_tool_matches_default_registry():
    for tool_name, tool_input in VALID_INPUTS.items():
        assert execute_tool(tool_name, tool_input) == DEFAULT_REGISTRY.execute(tool_name, tool_input)


def test_custom_registry_executes_its_own_tool(echo_registry):
    assert echo_registry.tools == [ECHO_SCHEMA]
    assert echo_registry.required_arguments == {"echo": {"text"}}
    assert echo_registry.execute("echo", {"text": "hi"}) == {"status": "found", "text": "hi"}


def test_custom_registry_rejects_tools_it_does_not_hold(echo_registry):
    result = echo_registry.execute("equipment_lookup", {"equipment_tag": "P-204"})

    assert result == {"status": "error", "message": "Tool 'equipment_lookup' is not registered."}
    assert execute_tool("echo", {"text": "hi"})["status"] == "error"


@pytest.mark.parametrize("tool_input, message", [
    ({}, "Invalid arguments for echo. Expected: ['text']"),
    ({"text": "hi", "extra": "x"}, "Invalid arguments for echo. Expected: ['text']"),
    ({"txt": "hi"}, "Invalid arguments for echo. Expected: ['text']"),
    ({"text": "  "}, "Tool argument must be a non-empty string."),
    ({"text": 1}, "Tool argument must be a non-empty string."),
    (None, "Tool input must be a JSON object."),
])
def test_custom_registry_validates_arguments(echo_registry, tool_input, message):
    assert echo_registry.execute("echo", tool_input) == {"status": "error", "message": message}


def test_custom_registry_handler_errors_are_generic(caplog):
    def broken(text):
        raise OSError("/secret/path")

    registry = ToolRegistry([ECHO_SCHEMA], {"echo": broken})

    assert registry.execute("echo", {"text": "hi"}) == {
        "status": "error",
        "message": "The requested tool could not be executed."
    }
    assert "/secret/path" in caplog.text


def test_custom_registry_rejects_non_dict_result():
    registry = ToolRegistry([ECHO_SCHEMA], {"echo": lambda text: "text"})

    assert registry.execute("echo", {"text": "hi"}) == {
        "status": "error",
        "message": "Tool returned an unexpected result."
    }


def test_registry_rejects_handler_schema_drift():
    with pytest.raises(RuntimeError, match="out of sync.*echo"):
        ToolRegistry([ECHO_SCHEMA], {})

    with pytest.raises(RuntimeError, match="out of sync.*extra"):
        ToolRegistry([ECHO_SCHEMA], {"echo": echo, "extra": echo})


def test_registry_rejects_duplicate_tool_names():
    with pytest.raises(RuntimeError, match="Duplicate.*echo"):
        ToolRegistry([ECHO_SCHEMA, ECHO_SCHEMA], {"echo": echo})


def test_registry_copies_its_inputs():
    handlers = {"echo": echo}
    tools = [ECHO_SCHEMA]
    registry = ToolRegistry(tools, handlers)

    handlers["other"] = echo
    tools.append({"name": "other"})

    assert set(registry.handlers) == {"echo"}
    assert len(registry.tools) == 1


def test_agent_runs_with_a_custom_registry(echo_registry):
    client = FakeClaudeClient([
        make_message([("toolu_1", "echo", {"text": "hi"})], "tool_use"),
        make_message(["Done"], "end_turn"),
    ])
    agent = BuildWiseAgent(
        client,
        system_prompt="test prompt",
        tools=echo_registry.tools,
        tool_executor=echo_registry.execute
    )

    result = agent.run("Echo hi")

    assert client.requests[0]["tools"] == [ECHO_SCHEMA]
    assert result.tool_calls[0]["result"] == {"status": "found", "text": "hi"}
    assert result.answer == "Done"
