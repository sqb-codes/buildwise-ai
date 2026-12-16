import pytest

from config import CLAUDE_DEFAULT_MODEL, CLAUDE_HAIKU_MODEL, CLAUDE_OPUS_MODEL, CLAUDE_SONNET_MODEL
from core.model_router import TaskType, detect_task, select_model


@pytest.mark.parametrize("task, expected", [
    ("Run a multi-step workflow over the register", TaskType.AGENTIC),
    ("Act as an agent for this job", TaskType.AGENTIC),
    ("Compare the datasheet with the spec", TaskType.COMPLEX),
    ("Find the ROOT CAUSE of the failure", TaskType.COMPLEX),
    ("Extract the MAWP value", TaskType.SIMPLE),
    ("Summarise the QA report", TaskType.SIMPLE),
    ("What does P-204 do?", TaskType.STANDARD),
])
def test_detect_task(task, expected):
    assert detect_task(task) == expected


def test_agentic_keywords_take_priority_over_complex_and_simple():
    assert detect_task("agent: compare and extract") == TaskType.AGENTIC


def test_complex_keywords_take_priority_over_simple():
    assert detect_task("compare and extract") == TaskType.COMPLEX


@pytest.mark.parametrize("task_type, expected", [
    (TaskType.SIMPLE, CLAUDE_HAIKU_MODEL),
    (TaskType.STANDARD, CLAUDE_SONNET_MODEL),
    (TaskType.COMPLEX, CLAUDE_OPUS_MODEL),
    (TaskType.AGENTIC, CLAUDE_OPUS_MODEL),
])
def test_select_model_maps_task_types(task_type, expected):
    assert select_model(task_type, None) == expected


def test_select_model_override_wins():
    assert select_model(TaskType.SIMPLE, "custom-model") == "custom-model"


def test_select_model_unknown_task_falls_back_to_default():
    assert select_model("unknown", None) == CLAUDE_DEFAULT_MODEL
