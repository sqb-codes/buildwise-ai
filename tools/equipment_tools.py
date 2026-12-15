"""
BuildWise AI - Equipment lookup tool

Collects every record and document section that mentions an equipment tag.
"""

import re

from document_engine import get_document_store
from schemas.document_models import EquipmentLookupResult, SourceRecord
from tools.document_tools import to_excerpt

# OIC tags look like P-204, V-118, ST-033, FL-072.
TAG_PATTERN = re.compile(r"[A-Z]{1,3}-\d{2,4}")


def equipment_lookup(equipment_tag: str) -> dict:
    tag = equipment_tag.strip().upper()

    if not TAG_PATTERN.fullmatch(tag):
        return EquipmentLookupResult(
            status="invalid_input",
            equipment_tag=tag[:50],
            message="Equipment tag must look like P-204, V-118 or ST-033."
        ).model_dump()

    chunks = get_document_store().find_by_tag(tag)

    if not chunks:
        return EquipmentLookupResult(
            status="not_found",
            equipment_tag=tag,
            message=(
                f"No records found for {tag} in the OIC dataset. "
                "Report this as missing information; do not infer values."
            )
        ).model_dump()

    # Spreadsheet rows keep their structured fields; PDF sections become excerpts.
    records = [SourceRecord(fields=c.fields, source=c.source) for c in chunks if c.fields]
    excerpts = [to_excerpt(c) for c in chunks if not c.fields]

    return EquipmentLookupResult(
        status="found",
        equipment_tag=tag,
        message=f"{len(records)} record(s) and {len(excerpts)} document excerpt(s) mention {tag}.",
        records=records,
        excerpts=excerpts
    ).model_dump()
