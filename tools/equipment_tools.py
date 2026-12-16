"""
BuildWise AI - Equipment lookup tool

Collects every record and document section that mentions an equipment tag.
"""

import re

from document_engine import TAG_PATTERN, get_document_store
from schemas.document_models import EquipmentLookupResult
from tools.document_tools import to_excerpt, to_record

TAG_REGEX = re.compile(TAG_PATTERN)
MAX_TAG_CHARS = 20

# Bounds tool output; the busiest real tag (P-204) has 16 matching chunks.
MAX_TAG_MATCHES = 25


def equipment_lookup(equipment_tag: str) -> dict:
    tag = equipment_tag.strip().upper()

    if len(tag) > MAX_TAG_CHARS or not TAG_REGEX.fullmatch(tag):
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

    omitted = max(len(chunks) - MAX_TAG_MATCHES, 0)
    chunks = chunks[:MAX_TAG_MATCHES]

    # Spreadsheet rows keep their structured fields; PDF sections become excerpts.
    records = [to_record(c) for c in chunks if c.fields]
    excerpts = [to_excerpt(c) for c in chunks if not c.fields]

    message = f"{len(records)} record(s) and {len(excerpts)} document excerpt(s) mention {tag}."
    if omitted:
        message += (
            f" {omitted} further match(es) were omitted to limit output; "
            "use document_search for more detail and do not infer their content."
        )

    return EquipmentLookupResult(
        status="found",
        equipment_tag=tag,
        message=message,
        records=records,
        excerpts=excerpts
    ).model_dump()
