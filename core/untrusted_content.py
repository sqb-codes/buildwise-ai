"""
Shared helpers for untrusted content: text going into a prompt, and JSON
coming back from Claude.

Document text, user tasks and Claude's own output (which may echo document
text) are all treated as data. Nothing here calls the API or imports config.
"""

import json
import re
from typing import TypeVar

from pydantic import BaseModel, ValidationError

FENCED_BLOCK = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)

ModelT = TypeVar("ModelT", bound=BaseModel)


def escape_tags(text: str) -> str:
    """
    Escape "<" so data cannot close its XML-style wrapper tag early
    """
    # Inside JSON the escape is still valid and decodes to the original text.
    return text.replace("<", "\\u003c")


def encode_untrusted(value) -> str:
    """
    JSON-encode untrusted text so its boundaries are preserved inside a prompt
    """
    return escape_tags(json.dumps(value, ensure_ascii=False))


def extract_json_object(raw_text: str) -> dict:
    """
    Pull one JSON object out of Claude's reply, tolerating code fences or prose
    """
    text = (raw_text or "").strip()

    fenced = FENCED_BLOCK.search(text)
    if fenced:
        text = fenced.group(1)

    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise ValueError("No JSON object found in the response")

    data = json.loads(text[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("The response JSON is not an object")
    return data


def parse_model_output(
    raw_text: str, model: type[ModelT], error_message: str
) -> ModelT:
    """
    Extract and validate a JSON object from Claude's reply.

    Raises RuntimeError(error_message), chained to the parse or validation
    error, so callers can show the message without exposing details.
    """
    try:
        return model.model_validate(extract_json_object(raw_text))
    except (ValueError, ValidationError) as ex:
        # json.JSONDecodeError is a ValueError subclass.
        raise RuntimeError(error_message) from ex
