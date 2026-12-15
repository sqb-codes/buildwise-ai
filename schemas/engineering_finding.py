"""
Define the expected structured output
Pydantic validates that claude's response
"""

from typing import Literal
from pydantic import BaseModel, Field

class EngineeringFindings(BaseModel):
    """
    Validates the structure for an engineering finding
    """
    status: Literal[
        "information",
        "potential_discrepancy",
        "missing_information"
    ]
    subject: str = Field(
        description="Equipment, document or topic being analyzed."
    )

    facts: list[str] = Field(
        description="Facts explicitly supported by the supplied information."
    )

    discrepancies: list[str] = Field(
        description="Potential inconsistencies identified in the information."
    )

    missing_information: list[str] = Field(
        description="Information required but not available."
    )

    recommended_actions: list[str] = Field(
        description="Suggested follow-up actions, not engineering approvals."
    )

    human_review_required: bool

