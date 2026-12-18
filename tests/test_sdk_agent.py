import asyncio

import pytest
from claude_agent_sdk import (
    AssistantMessage,
    CLINotFoundError,
    ProcessError,
    ResultMessage,
    StreamEvent,
    SystemMessage,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)

from core import sdk_agent
from core.sdk_agent import ask_buildwise, stream_buildwise


def make_result(**overrides):
    fields = dict(
        subtype="success",
        duration_ms=1200,
        duration_api_ms=900,
        is_error=False,
        num_turns=1,
        session_id="session-1",
    )
    fields.update(overrides)
    return ResultMessage(**fields)


def event(payload, parent_tool_use_id=None):
    return StreamEvent(uuid="u", session_id="session-1", event=payload, parent_tool_use_id=parent_tool_use_id)


def message_start(message_id):
    return event({"type": "message_start", "message": {"id": message_id}})


def text_delta(text, parent_tool_use_id=None):
    return event(
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        parent_tool_use_id=parent_tool_use_id,
    )


def assistant(*blocks, parent_tool_use_id=None, message_id=None):
    return AssistantMessage(
        content=list(blocks),
        model="test-model",
        parent_tool_use_id=parent_tool_use_id,
        message_id=message_id,
    )


@pytest.fixture
def fake_query(monkeypatch):
    """Replace the SDK's query() with a scripted message stream."""
    calls = []

    def install(messages, error=None):
        async def query(prompt, options):
            calls.append({"prompt": prompt, "options": options})
            for message in messages:
                yield message
            if error is not None:
                raise error

        monkeypatch.setattr(sdk_agent, "query", query)
        return calls

    return install


def collect(stream):
    async def run():
        return [chunk async for chunk in stream]

    return asyncio.run(run())


def test_stream_yields_each_assistant_text_block_in_order(fake_query):
    calls = fake_query(
        [
            SystemMessage(subtype="init", data={"tools": []}),
            assistant(TextBlock(text="M25 is "), TextBlock(text="25 MPa.")),
            assistant(TextBlock(text=" M30 is 30 MPa.")),
            make_result(),
        ]
    )

    stream = stream_buildwise("Compare M25 and M30")

    assert collect(stream) == ["M25 is ", "25 MPa.", " M30 is 30 MPa."]
    assert calls[0]["prompt"] == "Compare M25 and M30"
    assert calls[0]["options"].max_turns == 1
    assert calls[0]["options"].include_partial_messages is True


def test_stream_does_not_yield_tool_payloads(fake_query):
    fake_query(
        [
            assistant(
                TextBlock(text="Checking."),
                ToolUseBlock(id="t1", name="lookup", input={"tag": "P-204"}),
            ),
            UserMessage(
                content=[
                    ToolResultBlock(tool_use_id="t1", content="SECRET TOOL PAYLOAD")
                ]
            ),
            assistant(TextBlock(text="subagent text"), parent_tool_use_id="t1"),
            UserMessage(content="plain user echo"),
            assistant(TextBlock(text="Done.")),
            make_result(num_turns=2),
        ]
    )

    stream = stream_buildwise("Look up P-204")
    chunks = collect(stream)

    assert chunks == ["Checking.", "Done."]
    assert stream.result.tool_calls == 1
    assert stream.result.tool_results == 1


def test_stream_captures_final_result_metadata(fake_query):
    usage = {"input_tokens": 120, "output_tokens": 45}
    fake_query(
        [
            assistant(TextBlock(text="Answer.")),
            make_result(
                total_cost_usd=0.0123, usage=usage, stop_reason="end_turn", num_turns=1
            ),
        ]
    )

    stream = stream_buildwise("Question")
    assert stream.result is None
    collect(stream)

    result = stream.result
    assert result.subtype == "success"
    assert result.is_error is False
    assert result.total_cost_usd == 0.0123
    assert result.usage == usage
    assert result.stop_reason == "end_turn"
    assert result.duration_ms == 1200
    assert result.session_id == "session-1"


def test_stream_error_result_raises_after_capturing_metadata(fake_query):
    fake_query([make_result(subtype="error_during_execution", is_error=True)])

    stream = stream_buildwise("Question")
    with pytest.raises(RuntimeError, match="Agent execution failed"):
        collect(stream)
    assert stream.result.is_error is True


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (
            CLINotFoundError(cli_path="/secret/path/claude"),
            "Claude Code CLI was not found",
        ),
        (
            ProcessError("boom", exit_code=1, stderr="stack trace /secret"),
            "agent process failed",
        ),
    ],
)
def test_stream_maps_sdk_exception_to_safe_runtime_error(fake_query, error, expected):
    fake_query([assistant(TextBlock(text="partial"))], error=error)

    with pytest.raises(RuntimeError, match=expected) as excinfo:
        collect(stream_buildwise("Question"))

    assert "/secret" not in str(excinfo.value)
    assert excinfo.value.__cause__ is error


def test_stream_empty_response_raises(fake_query):
    fake_query([assistant(), make_result()])

    stream = stream_buildwise("Question")
    with pytest.raises(RuntimeError, match="empty response"):
        collect(stream)
    assert stream.result is not None


def test_stream_yields_text_deltas_without_repeating_full_message(fake_query):
    fake_query([
        message_start("msg_1"),
        text_delta("M25 "),
        text_delta("is 25 MPa."),
        event({"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "{}"}}),
        text_delta("hidden", parent_tool_use_id="t1"),
        assistant(TextBlock(text="M25 is 25 MPa."), message_id="msg_1"),
        message_start("msg_2"),
        text_delta(" Done."),
        assistant(TextBlock(text=" Done."), message_id="msg_2"),
        make_result(),
    ])

    assert collect(stream_buildwise("Question")) == ["M25 ", "is 25 MPa.", " Done."]


def test_stream_dedupes_by_flag_when_message_id_missing(fake_query):
    fake_query([
        text_delta("Streamed."),
        assistant(TextBlock(text="Streamed.")),
        assistant(TextBlock(text=" Not streamed.")),
        make_result(),
    ])

    assert collect(stream_buildwise("Question")) == ["Streamed.", " Not streamed."]


def test_stream_partial_false_uses_whole_blocks(fake_query):
    calls = fake_query([assistant(TextBlock(text="Whole block.")), make_result()])

    assert collect(stream_buildwise("Question", partial=False)) == ["Whole block."]
    assert calls[0]["options"].include_partial_messages is False


def test_stream_rejects_empty_question():
    with pytest.raises(ValueError):
        stream_buildwise("")


def test_ask_buildwise_contract_unchanged(fake_query):
    calls = fake_query([assistant(TextBlock(text="Part one."), TextBlock(text="Part two.")), make_result()])

    assert asyncio.run(ask_buildwise("Question")) == "Part one. Part two."
    assert calls[0]["options"].include_partial_messages is False
