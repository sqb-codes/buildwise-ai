"""
Unit tests for config validation and the app.py REPL, with no API calls.
"""

import importlib
import logging
import sys

import dotenv
import pytest

import app
import config
from conftest import FakeClaudeClient, make_message


@pytest.fixture
def reload_config(monkeypatch):
    """Re-import config under a patched environment, then restore it."""

    # A real .env could otherwise fill in variables a test removed.
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: False)

    yield lambda: importlib.reload(config)

    monkeypatch.undo()
    importlib.reload(config)


@pytest.mark.parametrize("value, expected", [("1", 1), ("5", 5), ("10", 10), ("25", 10)])
def test_max_tool_rounds_is_clamped_to_ten(reload_config, monkeypatch, value, expected):
    monkeypatch.setenv("MAX_TOOL_ROUNDS", value)

    assert reload_config().MAX_TOOL_ROUNDS == expected


@pytest.mark.parametrize("value, message", [("abc", "must be an integer"), ("0", "must be at least 1"), ("-3", "must be at least 1")])
def test_invalid_max_tool_rounds_raises(reload_config, monkeypatch, value, message):
    monkeypatch.setenv("MAX_TOOL_ROUNDS", value)

    with pytest.raises(ValueError, match=f"MAX_TOOL_ROUNDS {message}"):
        reload_config()


def test_defaults(reload_config, monkeypatch):
    for name in ("MAX_TOKENS", "MAX_TOOL_ROUNDS", "MAX_HISTORY_TURNS", "LOG_LEVEL"):
        monkeypatch.delenv(name, raising=False)

    module = reload_config()

    assert module.MAX_TOKENS == 2000
    assert module.MAX_TOOL_ROUNDS == 5
    assert module.MAX_HISTORY_TURNS == 10
    assert module.LOG_LEVEL == "WARNING"


def test_max_tokens_is_configurable(reload_config, monkeypatch):
    monkeypatch.setenv("MAX_TOKENS", "4096")

    assert reload_config().MAX_TOKENS == 4096


@pytest.mark.parametrize("name, value", [("MAX_TOKENS", "0"), ("MAX_TOKENS", "lots"), ("LOG_LEVEL", "VERBOSE")])
def test_invalid_optional_settings_raise(reload_config, monkeypatch, name, value):
    monkeypatch.setenv(name, value)

    with pytest.raises(ValueError, match=name):
        reload_config()


def test_missing_required_variable_raises(reload_config, monkeypatch):
    monkeypatch.delenv("CLAUDE_MODEL", raising=False)

    with pytest.raises(ValueError, match="Missing environment variable: CLAUDE_MODEL"):
        reload_config()


class FakeStore:
    def __init__(self, load_errors=None):
        self.load_errors = load_errors or {}


@pytest.fixture
def run_app(monkeypatch, capsys):
    """Run app.main() with scripted input and a scripted Claude client."""

    def run(inputs, responses=(), load_errors=None):
        monkeypatch.setattr(app, "configure_logging", lambda level: None)
        monkeypatch.setattr(app, "get_document_store", lambda: FakeStore(load_errors))
        monkeypatch.setattr(app, "load_system_prompt", lambda: "test prompt")
        fake_client = FakeClaudeClient(responses)
        monkeypatch.setattr("core.claude_client.ClaudeClient", lambda: fake_client)

        scripted = iter(inputs)
        monkeypatch.setattr("builtins.input", lambda prompt="": next(scripted))

        app.main()
        return capsys.readouterr().out, fake_client

    return run


def test_reset_question_and_exit(run_app):
    output, client = run_app(
        ["/reset", "What is P-204?", "exit"],
        [make_message(["P-204 is a pump."], "end_turn")]
    )

    assert "Conversation cleared." in output
    assert "P-204 is a pump." in output
    assert "Conversation message" not in output
    assert len(client.requests) == 1


def test_runtime_error_is_reported_and_loop_continues(run_app):
    output, client = run_app(
        ["First", "Second", "quit"],
        [RuntimeError("Could not connect to the Claude API."), make_message(["Recovered"], "end_turn")]
    )

    assert "Request failed: Could not connect to the Claude API." in output
    assert "Recovered" in output
    assert len(client.requests) == 2


def test_unexpected_error_prints_generic_message(run_app, monkeypatch, caplog):
    def broken_chat(self, user_message):
        raise KeyError("/secret/internal/detail")

    monkeypatch.setattr(app.BuildWiseAgent, "chat", broken_chat)

    output, _ = run_app(["Question", "exit"])

    assert "an unexpected error occurred" in output
    assert "/secret" not in output
    assert "/secret/internal/detail" in caplog.text


def test_load_errors_show_safe_reason(run_app):
    # The store only records user-safe reasons, so app.py prints them as-is.
    output, _ = run_app(["exit"], load_errors={"bad.pdf": "Encrypted PDFs are not supported."})

    assert "Warning: bad.pdf: Encrypted PDFs are not supported." in output


def test_config_error_is_reported_without_traceback(monkeypatch, capsys):
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.setenv("MAX_TOOL_ROUNDS", "many")
    # Force main() to import a fresh config; monkeypatch restores the original module.
    monkeypatch.delitem(sys.modules, "config")

    app.main()

    output = capsys.readouterr().out
    assert "Application error: MAX_TOOL_ROUNDS must be an integer" in output


def test_configure_logging_keeps_third_party_loggers_at_warning():
    names = app.PROJECT_LOGGERS + app.THIRD_PARTY_LOGGERS
    saved = {name: logging.getLogger(name).level for name in names}

    try:
        app.configure_logging("DEBUG")

        assert logging.getLogger("core").level == logging.DEBUG
        for name in app.THIRD_PARTY_LOGGERS:
            assert logging.getLogger(name).level == logging.WARNING

        app.configure_logging("ERROR")

        assert logging.getLogger("anthropic").level == logging.ERROR
    finally:
        # setLevel() also clears the logging module's level cache.
        for name, level in saved.items():
            logging.getLogger(name).setLevel(level)


def test_mode_and_budget_defaults(reload_config, monkeypatch):
    monkeypatch.delenv("BUILDWISE_MODE", raising=False)
    monkeypatch.delenv("MAX_API_CALLS_PER_REQUEST", raising=False)
    monkeypatch.delenv("MAX_RUN_SECONDS", raising=False)
    monkeypatch.delenv("MAX_RUN_TOKENS", raising=False)

    module = reload_config()

    assert module.BUILDWISE_MODE == "single"
    assert module.MAX_API_CALLS_PER_REQUEST == 15
    assert module.MAX_RUN_SECONDS == 120
    assert module.MAX_RUN_TOKENS == 50000


@pytest.mark.parametrize("value, expected", [("supervisor", "supervisor"), (" Supervisor ", "supervisor"), ("single", "single")])
def test_mode_is_configurable(reload_config, monkeypatch, value, expected):
    monkeypatch.setenv("BUILDWISE_MODE", value)

    assert reload_config().BUILDWISE_MODE == expected


@pytest.mark.parametrize("name, value", [
    ("BUILDWISE_MODE", "swarm"),
    ("MAX_API_CALLS_PER_REQUEST", "0"),
    ("MAX_RUN_SECONDS", "0"),
    ("MAX_RUN_SECONDS", "1.5"),
    ("MAX_RUN_TOKENS", "-1"),
    ("MAX_RUN_TOKENS", "abc"),
])
def test_invalid_mode_or_budget_raises(reload_config, monkeypatch, name, value):
    monkeypatch.setenv(name, value)

    with pytest.raises(ValueError, match=name):
        reload_config()


def test_supervisor_mode_runs_the_supervisor(run_app, monkeypatch):
    monkeypatch.setattr(config, "BUILDWISE_MODE", "supervisor")

    output, client = run_app(["What is P-204?", "exit"], [make_message(["Supervised answer."], "end_turn")])

    assert "Supervised answer." in output
    assert [tool["name"] for tool in client.requests[0]["tools"]] == [
        "ask_equipment_specialist", "ask_tq_specialist", "ask_document_specialist"
    ]


def test_single_mode_keeps_the_document_tools(run_app, monkeypatch):
    monkeypatch.setattr(config, "BUILDWISE_MODE", "single")

    _, client = run_app(["What is P-204?", "exit"], [make_message(["Answer."], "end_turn")])

    assert client.requests[0]["system"] == "test prompt"
    assert [tool["name"] for tool in client.requests[0]["tools"]] == [
        "equipment_lookup", "technical_query_lookup", "document_search"
    ]


def test_run_budgets_are_configurable(reload_config, monkeypatch):
    monkeypatch.setenv("MAX_RUN_SECONDS", "30")
    monkeypatch.setenv("MAX_RUN_TOKENS", "8000")

    module = reload_config()

    assert (module.MAX_RUN_SECONDS, module.MAX_RUN_TOKENS) == (30, 8000)


def test_single_mode_applies_the_token_budget(run_app, monkeypatch):
    monkeypatch.setattr(config, "BUILDWISE_MODE", "single")
    monkeypatch.setattr(config, "MAX_RUN_TOKENS", 20)
    tool_call = make_message([("toolu_1", "equipment_lookup", {"equipment_tag": "P-204"})], "tool_use")

    output, client = run_app(["What is P-204?", "exit"], [tool_call])

    # 15 tokens used of 20 leaves too little for a second call.
    assert "budget for this question was used up" in output
    assert len(client.requests) == 1
