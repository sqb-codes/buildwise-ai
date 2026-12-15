"""
Implement two-stage engineering analysis workflow
"""

import json
from pathlib import Path
from schemas.engineering_finding import EngineeringFindings

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def load_prompt(filename: str) -> str:
    """
    Load a prompt file from the prompt directory
    """
    prompt_path = PROJECT_ROOT / "prompts" / filename
    return prompt_path.read_text(encoding='utf-8')


def analyse_engineering_information(claude, source_text, user_task):
    """
    Run the two-stage engineering workflow
    """
    if not source_text:
        raise ValueError("Source information cannot be empty")

    extraction_prompt = load_prompt("extraction_prompt.txt")

    # Explicitly identify source content as untrusted data
    # JSON encoding helps preserve its boundaries
    encoded_source = json.dumps(source_text, ensure_ascii=False)

    extraction_request = f"""
    USER Task:
    {user_task}

    SOURCE INFORMATION (UNTRUSTED DATA):
    {encoded_source}

    Analyse the source information and return required JSON
    """

    raw_json = claude.generate_response(
        user_prompt=extraction_request,
        system_prompt=extraction_prompt
    )

    findings = EngineeringFindings.model_validate_json(raw_json)
    validated_json = findings.model_dump_json(indent=2)

    report_prompt = load_prompt("report_prompt.txt")

    report_request = f"""
    USER TASK:
    {user_task}

    VALIDATED ENGINEERING FINDINGS:
    {validated_json}

    Generate the final engineering report
    """

    final_report = claude.generate_response(
        user_prompt=report_request,
        system_prompt=report_prompt
    )

    return findings, final_report



