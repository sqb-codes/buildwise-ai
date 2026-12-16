"""
Integration check script: Claude tool selection.

Not a pytest test: it defines no test_ functions, so pytest collects nothing.
Run it directly with: python -m tests.test_claude_tool_selection

This script makes a real API call.
It does NOT execute the selected Python tool.
"""

from tools.tools_definition import BUILDWISE_TOOLS
from core.claude_client import ClaudeClient
from prompt_loader import load_system_prompt


def main():

    # Initialize the existing BuildWise Claude client.
    claude = ClaudeClient()

    # Load the existing BuildWise system prompt.
    system_prompt = load_system_prompt()

    # Ask a question that should require equipment lookup.
    user_prompt = (
        "Retrieve the engineering specifications for equipment "
        "P-204 in the Orion Industrial Complex. "
        "Use the equipment_lookup tool."
    )

    # Send the available tool definitions to Claude.
    response = claude.request_tool_selection(
        user_prompt=user_prompt,
        tools=BUILDWISE_TOOLS,
        system_prompt=system_prompt
    )

    print("\nClaude stop reason:", response.stop_reason)

    # Inspect every response block.
    for block in response.content:

        if block.type == "text":
            print("\nClaude text:")
            print(block.text)

        elif block.type == "tool_use":
            print("\nClaude requested a tool:")
            print("Tool name:", block.name)
            print("Tool arguments:", block.input)
            print("Tool call ID:", block.id)

    # Confirm that Claude requested a tool.
    tool_calls = [
        block
        for block in response.content
        if block.type == "tool_use"
    ]

    assert response.stop_reason == "tool_use", (
        "Claude did not return a tool-use response."
    )

    assert len(tool_calls) > 0, (
        "No tool was requested by Claude."
    )

    assert tool_calls[0].name == "equipment_lookup", (
        "Claude selected an unexpected tool."
    )

    assert tool_calls[0].input["equipment_tag"] == "P-204"

    print("\nTool selection test passed!")


if __name__ == "__main__":
    main()