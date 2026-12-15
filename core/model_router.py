from enum import Enum
from config import (
    CLAUDE_DEFAULT_MODEL,
    CLAUDE_HAIKU_MODEL,
    CLAUDE_SONNET_MODEL,
    CLAUDE_OPUS_MODEL
)


class TaskType(str, Enum):
    SIMPLE = "simple"
    STANDARD = "standard"
    COMPLEX = "complex"
    AGENTIC = "agentic"

MODEL_MAP = {
    TaskType.SIMPLE: CLAUDE_HAIKU_MODEL,
    TaskType.STANDARD: CLAUDE_SONNET_MODEL,
    TaskType.COMPLEX: CLAUDE_OPUS_MODEL,
    TaskType.AGENTIC: CLAUDE_OPUS_MODEL
}


def select_model(task_type, override_model):
    if override_model:
        return override_model

    return MODEL_MAP.get(task_type, CLAUDE_DEFAULT_MODEL)


def detect_task(user_task):
    task = user_task.lower()

    agentic_keywords = [
        "multi-step workflow",
        "agent",
        "agent workflow",
        "long-running workflow"
    ]

    complex_keywords = [
        "root cause",
        "compare",
        "analyse",
        "risk assessment",
        "investigate"
    ]

    simple_keywords = [
        "classify",
        "summarise",
        "extract",
        "identify",
        "categorize"
    ]

    if any(word in task for word in agentic_keywords):
        return TaskType.AGENTIC

    if any(word in task for word in complex_keywords):
        return TaskType.COMPLEX

    if any(word in task for word in simple_keywords):
        return TaskType.SIMPLE

    return TaskType.STANDARD    
    
