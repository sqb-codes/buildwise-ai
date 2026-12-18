"""
Deterministic checks for specialist reports.

A fact is supported only when its citation matches a citation in the
specialist's own tool results. Unsupported facts are removed and returned
separately, the report status is downgraded, and human review is required.
No API calls are made here.
"""

import logging
from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from core.untrusted_content import parse_model_output
from schemas.document_models import SourceReference
from schemas.specialist_report import CitedFact, SpecialistReport

logger = logging.getLogger(__name__)

INVALID_REPORT_MESSAGE = "The specialist returned a report in an unexpected format."


class ReportVerification(BaseModel):
    """
    A specialist report after citation checks
    """

    model_config = ConfigDict(extra="forbid")

    report: SpecialistReport = Field(
        description="The report with only supported facts kept."
    )
    unsupported_facts: list[CitedFact] = Field(default_factory=list)
    error: str | None = Field(
        default=None, description="User-safe reason the report was rejected, if it was."
    )

    @property
    def verified(self) -> bool:
        return self.error is None and not self.unsupported_facts


def normalize_citation(citation: str) -> str:
    return " ".join(citation.split())


def collect_citations(tool_results: Iterable[dict]) -> set[str]:
    """
    Return the citations found in tool results.

    Takes RunResult.tool_calls entries and reads only each entry's
    "result". tool_input is ignored because Claude wrote it.
    """
    citations = set()

    def walk(node):
        if isinstance(node, dict):
            source = node.get("source")
            # Only a "source" object counts. Document text and spreadsheet
            # fields are strings, so file content cannot add a citation.
            if isinstance(source, dict):
                try:
                    # Recompute the citation from its parts instead of
                    # trusting the stored string.
                    citations.add(
                        normalize_citation(
                            SourceReference.model_validate(source).citation
                        )
                    )
                except ValidationError:
                    pass
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    for entry in tool_results:
        if isinstance(entry, dict):
            walk(entry.get("result"))

    return citations


def verify_report(
    report: SpecialistReport, tool_results: Iterable[dict]
) -> ReportVerification:
    """
    Keep only facts whose citation appears in the specialist's tool results
    """
    allowed = collect_citations(tool_results)

    supported, unsupported = [], []
    for fact in report.facts:
        target = (
            supported if normalize_citation(fact.citation) in allowed else unsupported
        )
        target.append(fact)

    if not unsupported:
        status = report.status
    elif supported:
        status = "partial"
    else:
        status = "no_evidence"

    if unsupported:
        logger.warning(
            "Removed %d unsupported fact(s) from a specialist report", len(unsupported)
        )

    human_review_required = (
        report.human_review_required
        or bool(unsupported or report.discrepancies or report.missing_information)
        or status in ("no_evidence", "failed")
    )

    checked = SpecialistReport(
        status=status,
        facts=supported,
        missing_information=report.missing_information,
        discrepancies=report.discrepancies,
        human_review_required=human_review_required,
    )

    return ReportVerification(report=checked, unsupported_facts=unsupported)


def validate_specialist_output(
    raw_text: str, tool_results: Iterable[dict]
) -> ReportVerification:
    """
    Parse and verify Claude's raw report text. Never raises: an unparseable
    or invalid report becomes a "failed" report that requires human review.
    """
    try:
        report = parse_model_output(raw_text, SpecialistReport, INVALID_REPORT_MESSAGE)
    except RuntimeError as ex:
        # Log only the error type; the raw text echoes untrusted documents.
        logger.warning("Specialist report rejected: %s", type(ex.__cause__).__name__)
        return ReportVerification(
            report=SpecialistReport(status="failed", human_review_required=True),
            error=INVALID_REPORT_MESSAGE,
        )

    return verify_report(report, tool_results)
