"""
Define the structured report a specialist agent returns.

A specialist's report comes from Claude reading untrusted documents, so it is
validated twice: here for shape and internal consistency, and by
core.report_validation for citations that must match the specialist's own
tool results.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from schemas.document_models import ToolStatus

SpecialistStatus = Literal["complete", "partial", "no_evidence", "failed"]

MAX_TEXT_LENGTH = 1000
MAX_CITATION_LENGTH = 200
MAX_ITEMS = 50

ReportText = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_TEXT_LENGTH),
]


class CitedFact(BaseModel):
    """
    One statement and the tool-result citation that supports it
    """

    model_config = ConfigDict(extra="forbid")

    statement: ReportText
    citation: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True, min_length=1, max_length=MAX_CITATION_LENGTH
        ),
    ] = Field(description="Copied exactly from a tool result's source citation.")


class SpecialistReport(BaseModel):
    """
    Validates the structure of a specialist agent's report
    """

    model_config = ConfigDict(extra="forbid")

    status: SpecialistStatus
    facts: list[CitedFact] = Field(default_factory=list, max_length=MAX_ITEMS)
    missing_information: list[ReportText] = Field(
        default_factory=list, max_length=MAX_ITEMS
    )
    discrepancies: list[ReportText] = Field(default_factory=list, max_length=MAX_ITEMS)
    human_review_required: bool

    @model_validator(mode="after")
    def status_matches_facts(self):
        # "complete" and "partial" claim evidence; the other two cannot carry any.
        if self.status in ("complete", "partial") and not self.facts:
            raise ValueError(
                f"A '{self.status}' report must contain at least one fact."
            )
        if self.status in ("no_evidence", "failed") and self.facts:
            raise ValueError(f"A '{self.status}' report must not contain facts.")
        return self


class DelegationResult(BaseModel):
    """
    What a delegation tool returns to the supervisor
    """
    model_config = ConfigDict(extra="forbid")

    status: ToolStatus
    specialist: str
    message: str
    report: SpecialistReport | None = None
    unsupported_fact_count: int = Field(
        default=0,
        description="Facts removed because their citations did not match. "
                    "Their text is not passed on."
    )
