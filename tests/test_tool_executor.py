"""
Unit tests for the tool allowlist and argument validation.
"""

from core import tool_executor
from core.tool_executor import REQUIRED_ARGUMENTS, TOOL_HANDLERS, execute_tool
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
