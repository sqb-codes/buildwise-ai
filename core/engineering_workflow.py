"""
Implement two-stage engineering analysis workflow
"""

import json
import re
from pathlib import Path

from pydantic import ValidationError

from schemas.engineering_finding import EngineeringFindings

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FENCED_BLOCK = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def load_prompt(filename: str) -> str:
    """
    Load a prompt file from the prompt directory
    """
    prompt_path = PROJECT_ROOT / "prompts" / filename
    return prompt_path.read_text(encoding='utf-8')


def encode_untrusted(value) -> str:
    """
    JSON-encode untrusted text so its boundaries are preserved inside a prompt
    """
    # Escaping "<" stops the data from closing its XML-style wrapper tag early;
    # the result is still valid JSON and decodes to the original text.
    return json.dumps(value, ensure_ascii=False).replace("<", "\\u003c")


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

    data = json.loads(text[start:end + 1])
    if not isinstance(data, dict):
        raise ValueError("The response JSON is not an object")
    return data


def parse_findings(raw_text: str) -> EngineeringFindings:
    """
    Validate Claude's extraction output, raising a user-safe RuntimeError on failure
    """
    try:
        return EngineeringFindings.model_validate(extract_json_object(raw_text))
    except (ValueError, ValidationError) as ex:
        # json.JSONDecodeError is a ValueError subclass.
        raise RuntimeError(
            "Claude returned engineering findings in an unexpected format. "
            "Please try again."
        ) from ex


def analyse_engineering_information(claude, source_text, user_task):
    """
    Run the two-stage engineering workflow
    """
    if not source_text:
        raise ValueError("Source information cannot be empty")

    extraction_prompt = load_prompt("extraction_prompt.txt")

    # Explicitly identify the task and source content as untrusted data
    encoded_task = encode_untrusted(user_task)
    encoded_source = encode_untrusted(source_text)

    extraction_request = f"""
    <user_task>
    {encoded_task}
    </user_task>

    <source_information untrusted="true">
    {encoded_source}
    </source_information>

    Analyse the source information and return required JSON
    """

    raw_json = claude.generate_response(
        user_prompt=extraction_request,
        system_prompt=extraction_prompt,
        conversation_history=[]
    )

    findings = parse_findings(raw_json)
    # Findings text came from Claude reading untrusted data, so escape it too.
    validated_json = findings.model_dump_json(indent=2).replace("<", "\\u003c")

    report_prompt = load_prompt("report_prompt.txt")

    report_request = f"""
    <user_task>
    {encoded_task}
    </user_task>

    <validated_findings>
    {validated_json}
    </validated_findings>

    Generate the final engineering report
    """

    final_report = claude.generate_response(
        user_prompt=report_request,
        system_prompt=report_prompt,
        conversation_history=[]
    )

    return findings, final_report
