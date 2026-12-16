"""
Unit tests for the tool allowlist and argument validation.
"""

import inspect
import logging

import pytest

from core import tool_executor
from core.tool_executor import REQUIRED_ARGUMENTS, TOOL_HANDLERS, check_tool_registry, execute_tool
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
