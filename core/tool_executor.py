"""
BuildWise AI - Tool Execution Engine

Maps Claude's requested tool names to approved Python functions.

Claude cannot execute Python directly.
Only functions registered in TOOL_HANDLERS can run.
"""

import logging
import time

from tools.document_tools import search_documents
from tools.equipment_tools import equipment_lookup
from tools.query_tools import technical_query_lookup
from tools.tools_definition import BUILDWISE_TOOLS

logger = logging.getLogger(__name__)


# Allowlist of functions Claude is permitted to invoke.
TOOL_HANDLERS = {
    "equipment_lookup": equipment_lookup,
    "technical_query_lookup": technical_query_lookup,
    "document_search": search_documents
}

# Required arguments come from the tool schemas Claude sees, so the two
# cannot drift apart.
REQUIRED_ARGUMENTS = {
    tool["name"]: set(tool["input_schema"]["required"])
    for tool in BUILDWISE_TOOLS
}


def check_tool_registry(handlers: dict, required_arguments: dict) -> None:
    """Fail at import if the handler allowlist and the tool schemas differ."""

    if handlers.keys() != required_arguments.keys():
        raise RuntimeError(
            "TOOL_HANDLERS and BUILDWISE_TOOLS are out of sync. "
            f"Handlers only: {sorted(handlers.keys() - required_arguments.keys())}; "
            f"schemas only: {sorted(required_arguments.keys() - handlers.keys())}"
        )


check_tool_registry(TOOL_HANDLERS, REQUIRED_ARGUMENTS)


def execute_tool(tool_name: str, tool_input: dict | None) -> dict:
    """
    Execute one registered tool safely.

    Unknown tools and invalid arguments are rejected.
    """

    if tool_name not in TOOL_HANDLERS:
        return {
            "status": "error",
            "message": f"Tool '{tool_name}' is not registered."
        }

    if not isinstance(tool_input, dict):
        return {
            "status": "error",
            "message": "Tool input must be a JSON object."
        }

    handler = TOOL_HANDLERS[tool_name]

    required = REQUIRED_ARGUMENTS[tool_name]

    if set(tool_input.keys()) != required:
        return {
            "status": "error",
            "message": (
                f"Invalid arguments for {tool_name}. "
                f"Expected: {sorted(required)}"
            )
        }

    if not all(isinstance(value, str) and value.strip() for value in tool_input.values()):
        return {
            "status": "error",
            "message": "Tool argument must be a non-empty string."
        }

    started = time.perf_counter()

    try:
        result = handler(**tool_input)

        logger.info(
            "Tool %s(%s) -> %s in %.0f ms",
            tool_name,
            str(tool_input)[:200],
            result.get("status") if isinstance(result, dict) else type(result).__name__,
            (time.perf_counter() - started) * 1000
        )

        if not isinstance(result, dict):
            return {
                "status": "error",
                "message": "Tool returned an unexpected result."
            }

        return result

    except Exception:
        # Do not expose internal paths, credentials, or stack traces
        # to Claude or the end user; keep them in the local log only.
        logger.exception("Tool %s failed", tool_name)
        return {
            "status": "error",
            "message": "The requested tool could not be executed."
        }