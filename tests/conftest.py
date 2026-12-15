"""
Shared pytest configuration for BuildWise AI.

config.py raises at import time when required environment variables are
missing, so offline runs get dummy values before any project import.
Live runs (RUN_LIVE_TESTS=1) skip this so load_dotenv() supplies real values.
"""

import os

import pytest

LIVE_TESTS_ENABLED = os.getenv("RUN_LIVE_TESTS") == "1"

if not LIVE_TESTS_ENABLED:
    for name in (
        "ANTHROPIC_KEY",
        "CLAUDE_MODEL",
        "CLAUDE_HAIKU_MODEL",
        "CLAUDE_SONNET_MODEL",
        "CLAUDE_OPUS_MODEL",
    ):
        os.environ.setdefault(name, f"test-{name.lower()}")


def pytest_collection_modifyitems(config, items):
    if LIVE_TESTS_ENABLED:
        return

    skip_live = pytest.mark.skip(reason="Set RUN_LIVE_TESTS=1 to run live API tests.")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)


@pytest.fixture(scope="session")
def document_store():
    from config import DOCUMENTS_DIR
    from document_engine import build_document_store

    return build_document_store(DOCUMENTS_DIR)


class FakeClaudeClient:
    """
    Stands in for ClaudeClient: returns scripted responses from create_message()
    and records each request. A scripted exception is raised instead of returned.
    """

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def create_message(self, **request):
        import copy

        # The agent keeps appending to the same list, so snapshot it.
        self.requests.append(copy.deepcopy(request))
        response = self.responses.pop(0)

        if isinstance(response, Exception):
            raise response
        return response


def make_message(content, stop_reason):
    from anthropic.types import Message, TextBlock, ToolUseBlock, Usage

    blocks = [
        TextBlock(type="text", text=item) if isinstance(item, str)
        else ToolUseBlock(type="tool_use", id=item[0], name=item[1], input=item[2])
        for item in content
    ]

    return Message(
        id="msg_test",
        type="message",
        role="assistant",
        model="test-model",
        content=blocks,
        stop_reason=stop_reason,
        stop_sequence=None,
        usage=Usage(input_tokens=10, output_tokens=5)
    )
