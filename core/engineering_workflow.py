"""
Implement two-stage engineering analysis workflow
"""

from pathlib import Path

# Re-exported so existing imports from this module keep working.
from core.untrusted_content import (  # noqa: F401
    FENCED_BLOCK,
    encode_untrusted,
    escape_tags,
    extract_json_object,
    parse_model_output,
)
from schemas.engineering_finding import EngineeringFindings

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_prompt(filename: str) -> str:
    """
    Load a prompt file from the prompt directory
    """
    prompt_path = PROJECT_ROOT / "prompts" / filename
    return prompt_path.read_text(encoding='utf-8')


def parse_findings(raw_text: str) -> EngineeringFindings:
    """
    Validate Claude's extraction output, raising a user-safe RuntimeError on failure
    """
    return parse_model_output(
        raw_text,
        EngineeringFindings,
        "Claude returned engineering findings in an unexpected format. "
        "Please try again."
    )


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
    validated_json = escape_tags(findings.model_dump_json(indent=2))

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
