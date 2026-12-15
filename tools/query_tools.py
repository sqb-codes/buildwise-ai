"""
BuildWise AI - Technical query lookup tool

Reads a technical query (TQ) from the OIC Technical Query Register.
"""

import re

from document_engine import get_document_store
from schemas.document_models import SourceRecord, TechnicalQueryResult

TQ_PATTERN = re.compile(r"TQ-\d{4}")


def technical_query_lookup(query_id: str) -> dict:
    tq_id = query_id.strip().upper()

    if not TQ_PATTERN.fullmatch(tq_id):
        return TechnicalQueryResult(
            status="invalid_input",
            query_id=tq_id[:50],
            message="Technical query ID must look like TQ-0001."
        ).model_dump()

    store = get_document_store()
    row = store.find_row("TQ_Register", "TQ_ID", tq_id)

    if row is None:
        return TechnicalQueryResult(
            status="not_found",
            query_id=tq_id,
            message=(
                f"{tq_id} is not in the Technical Query Register. "
                "Report this as missing information; do not infer details."
            )
        ).model_dump()

    status_code = store.find_row("Status_Codes", "Status", row.fields.get("Status", ""))

    return TechnicalQueryResult(
        status="found",
        query_id=tq_id,
        message=f"{tq_id} found in the Technical Query Register.",
        record=SourceRecord(fields=row.fields, source=row.source),
        status_meaning=status_code.fields.get("Meaning") if status_code else None
    ).model_dump()
