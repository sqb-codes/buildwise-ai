"""
Unit tests for ClaudeClient error mapping, with the SDK call replaced.
"""

import anthropic
import httpx2 as httpx  # the HTTP library the anthropic SDK is built on
import pytest

from conftest import make_message
from core.claude_client import API_ERROR_MESSAGES, ClaudeClient

REQUEST = httpx.Request("POST", "https://api.anthropic.com/v1/messages")


def status_error(error_type, status_code):
    return error_type("error", response=httpx.Response(status_code, request=REQUEST), body=None)


@pytest.fixture
def client(monkeypatch):
    claude = ClaudeClient()
    calls = []

    def respond_with(result):
        def create(**request):
            calls.append(request)
            if isinstance(result, Exception):
                raise result
            return result

        monkeypatch.setattr(claude.client.messages, "create", create)

    claude.respond_with = respond_with
    claude.calls = calls
    return claude


@pytest.mark.parametrize("error, expected", [
    (status_error(anthropic.AuthenticationError, 401), "Authentication failed"),
    (status_error(anthropic.PermissionDeniedError, 403), "not permitted"),
    (status_error(anthropic.RateLimitError, 429), "rate limit"),
    (status_error(anthropic.BadRequestError, 400), "rejected the request.*/reset"),
    (status_error(anthropic.InternalServerError, 500), "temporarily unavailable"),
    (anthropic.APITimeoutError(request=REQUEST), "timed out"),
    (anthropic.APIConnectionError(request=REQUEST), "Could not connect"),
    (status_error(anthropic.NotFoundError, 404), "Model not found; check CLAUDE_MODEL"),
    (status_error(anthropic.ConflictError, 409), "Claude API error: ConflictError"),
    (status_error(anthropic.UnprocessableEntityError, 422), "Claude API error: UnprocessableEntityError"),
])
def test_api_errors_become_runtime_errors(client, error, expected):
    client.respond_with(error)

    with pytest.raises(RuntimeError, match=expected) as raised:
        client.create_message(messages=[{"role": "user", "content": "hi"}], system="s")

    assert raised.value.__cause__ is error


def test_create_message_uses_defaults_and_omits_tools_when_absent(client):
    client.respond_with(make_message(["ok"], "end_turn"))

    client.create_message(messages=[], system="s")

    assert client.calls[0]["model"] == client.model
    assert client.calls[0]["max_tokens"] == client.max_tokens
    assert "tools" not in client.calls[0]


def test_generate_response_behaviour_is_unchanged(client):
    client.respond_with(make_message(["Line 1", "Line 2"], "end_turn"))
    history = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]

    assert client.generate_response("c", "system", history) == "Line 1\nLine 2"
    assert len(history) == 2
    assert client.calls[0]["messages"][-1] == {"role": "user", "content": "c"}


def test_generate_response_rejects_empty_prompt(client):
    with pytest.raises(ValueError):
        client.generate_response("", "system", [])


def test_request_tool_selection_passes_tools(client):
    client.respond_with(make_message([("toolu_1", "equipment_lookup", {"equipment_tag": "P-204"})], "tool_use"))

    response = client.request_tool_selection("P-204?", tools=[{"name": "t"}], system_prompt="s")

    assert response.stop_reason == "tool_use"
    assert client.calls[0]["max_tokens"] == 1024
    assert client.calls[0]["tool_choice"] == {"type": "auto"}


def test_not_found_is_listed_before_its_parent():
    error_types = [error_type for error_type, _ in API_ERROR_MESSAGES]

    # A subclass listed after its parent would never be matched.
    for index, error_type in enumerate(error_types):
        for parent in error_types[:index]:
            assert not issubclass(error_type, parent), (error_type, parent)


def test_non_api_errors_propagate_unwrapped(client):
    error = ValueError("bad request shape")
    client.respond_with(error)

    with pytest.raises(ValueError) as raised:
        client.create_message(messages=[], system="s")

    assert raised.value is error


def test_tool_choice_defaults_to_auto_when_tools_passed(client):
    client.respond_with(make_message(["ok"], "end_turn"))

    client.create_message(messages=[], system="s", tools=[{"name": "t"}])

    assert client.calls[0]["tool_choice"] == {"type": "auto"}


def test_tool_choice_none_is_passed_through(client):
    client.respond_with(make_message(["ok"], "end_turn"))

    client.create_message(messages=[], system="s", tools=[{"name": "t"}], tool_choice={"type": "none"})

    assert client.calls[0]["tool_choice"] == {"type": "none"}


def test_cache_system_adds_cache_control(client):
    client.respond_with(make_message(["ok"], "end_turn"))

    client.create_message(messages=[], system="prompt", cache_system=True)

    assert client.calls[0]["system"] == [
        {"type": "text", "text": "prompt", "cache_control": {"type": "ephemeral"}}
    ]


def test_system_stays_plain_text_without_caching(client):
    client.respond_with(make_message(["ok"], "end_turn"))

    client.create_message(messages=[], system="prompt")

    assert client.calls[0]["system"] == "prompt"


def test_sdk_client_has_explicit_timeout_and_retries():
    sdk_client = ClaudeClient().client

    assert sdk_client.timeout == 60
    assert sdk_client.max_retries == 2
