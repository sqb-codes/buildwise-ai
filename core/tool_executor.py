"""
BuildWise AI - Tool Execution Engine

Maps Claude's requested tool names to approved Python functions.

Claude cannot execute Python directly.
Only functions registered in a ToolRegistry can run.

ToolRegistry pairs tool schemas with their handlers so specialist agents
can each have their own tool set. DEFAULT_REGISTRY holds the BuildWise
tools; execute_tool(), TOOL_HANDLERS and REQUIRED_ARGUMENTS are kept as
module-level aliases of it for existing callers.
"""

import logging
import time
from typing import Callable

from tools.document_tools import search_documents
from tools.equipment_tools import equipment_lookup
from tools.query_tools import technical_query_lookup
from tools.tools_definition import BUILDWISE_TOOLS

logger = logging.getLogger(__name__)


def check_tool_registry(handlers: dict, required_arguments: dict) -> None:
    """Fail fast if a handler allowlist and its tool schemas differ."""

    if handlers.keys() != required_arguments.keys():
        raise RuntimeError(
            "Tool handlers and tool schemas are out of sync. "
            f"Handlers only: {sorted(handlers.keys() - required_arguments.keys())}; "
            f"schemas only: {sorted(required_arguments.keys() - handlers.keys())}"
        )


class ToolRegistry:
    """
    An allowlist of tools: the schemas Claude sees, the Python handler for
    each, and the required arguments used to validate every call.
    """

    def __init__(self, tools: list[dict], handlers: dict[str, Callable[..., dict]]):
        names = [tool["name"] for tool in tools]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise RuntimeError(f"Duplicate tool names in schemas: {duplicates}")

        self.tools = list(tools)
        self.handlers = dict(handlers)

        # Required arguments come from the tool schemas Claude sees, so the
        # two cannot drift apart.
        self.required_arguments = {
            tool["name"]: set(tool["input_schema"]["required"])
            for tool in self.tools
        }

        check_tool_registry(self.handlers, self.required_arguments)

    def subset(self, names: list[str]) -> "ToolRegistry":
        """Return a new registry holding only the named tools."""

        unknown = sorted(set(names) - self.handlers.keys())
        if unknown:
            raise ValueError(f"Tools not in this registry: {unknown}")

        return ToolRegistry(
            [tool for tool in self.tools if tool["name"] in names],
            {name: self.handlers[name] for name in names}
        )

    def execute(self, tool_name: str, tool_input: dict | None) -> dict:
        """
        Execute one registered tool safely.

        Unknown tools and invalid arguments are rejected.
        """

        if tool_name not in self.handlers:
            return {
                "status": "error",
                "message": f"Tool '{tool_name}' is not registered."
            }

        if not isinstance(tool_input, dict):
            return {
                "status": "error",
                "message": "Tool input must be a JSON object."
            }

        handler = self.handlers[tool_name]

        required = self.required_arguments[tool_name]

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


DEFAULT_REGISTRY = ToolRegistry(
    BUILDWISE_TOOLS,
    {
        "equipment_lookup": equipment_lookup,
        "technical_query_lookup": technical_query_lookup,
        "document_search": search_documents
    }
)

# Aliases of the default registry's own dicts, not copies, so changes made
# through either name (for example monkeypatching in tests) are seen by both.
TOOL_HANDLERS = DEFAULT_REGISTRY.handlers
REQUIRED_ARGUMENTS = DEFAULT_REGISTRY.required_arguments


def execute_tool(tool_name: str, tool_input: dict | None) -> dict:
    """Execute one tool from the default BuildWise registry."""

    return DEFAULT_REGISTRY.execute(tool_name, tool_input)
