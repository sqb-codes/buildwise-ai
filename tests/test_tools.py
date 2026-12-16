"""
Unit tests for the BuildWise tool handlers against the real OIC dataset,
plus synthetic stores for limits and edge cases.
"""

import pytest

from document_engine import DocumentStore
from schemas.document_models import (
    DocumentChunk,
    DocumentSearchResult,
    EquipmentLookupResult,
    SourceReference,
    TechnicalQueryResult
)
from tools import equipment_tools, query_tools
from tools.document_tools import MAX_EXCERPT_CHARS, search_documents, to_excerpt
from tools.equipment_tools import MAX_TAG_MATCHES, equipment_lookup
from tools.query_tools import technical_query_lookup


def citations(items):
    return {item["source"]["citation"] for item in items}


def test_equipment_lookup_returns_cited_p204_evidence():
    result = equipment_lookup("P-204")

    EquipmentLookupResult.model_validate(result)
    assert result["status"] == "found"
    assert {"OIC-ME-DS-204 Rev A §2, p.1", "OIC-ENG-SP-001 Rev B §3, p.1"} <= citations(result["excerpts"])

    mawp = next(e for e in result["excerpts"] if e["source"]["citation"] == "OIC-ME-DS-204 Rev A §2, p.1")
    assert "16\nbar(g)" in mawp["text"]

    material = next(r for r in result["records"] if r["fields"].get("Item_ID") == "MAT-001")
    assert material["fields"]["Status"] == "Pending"

    document_status = next(r for r in result["records"] if r["source"]["sheet"] == "Document_Status")
    assert document_status["fields"]["Vendor_Drawing"] == "Missing"


def test_equipment_lookup_normalizes_tag():
    result = equipment_lookup("  st-033 ")

    assert result["status"] == "found"
    assert result["equipment_tag"] == "ST-033"
    assert any("Rating not stated" in e["text"] for e in result["excerpts"])


def test_equipment_lookup_unknown_tag_is_not_found():
    result = equipment_lookup("X-999")

    assert result["status"] == "not_found"
    assert result["records"] == [] and result["excerpts"] == []
    assert "do not infer" in result["message"]


def test_equipment_lookup_rejects_malformed_tags():
    for bad_tag in ("P204", "../etc/passwd", "P-204; DROP TABLE", "A" * 500):
        result = equipment_lookup(bad_tag)
        assert result["status"] == "invalid_input"
        assert len(result["equipment_tag"]) <= 50


def test_technical_query_lookup_includes_status_meaning():
    result = technical_query_lookup("tq-0002")

    TechnicalQueryResult.model_validate(result)
    assert result["status"] == "found"
    assert result["record"]["fields"]["Tag"] == "ST-033"
    assert result["record"]["fields"]["Status"] == "Open"
    assert result["status_meaning"] == "Recorded and awaiting authorized action."
    assert result["record"]["source"]["citation"] == "06_Technical_Query_Register / TQ_Register row 3"


def test_technical_query_lookup_unknown_and_invalid():
    assert technical_query_lookup("TQ-9999")["status"] == "not_found"
    assert technical_query_lookup("0001")["status"] == "invalid_input"


def test_document_search_returns_ranked_cited_results():
    result = search_documents("seal plan")

    DocumentSearchResult.model_validate(result)
    assert result["status"] == "found"
    assert result["results"][0]["source"]["citation"] == "OIC-ME-DS-204 Rev A §3, p.1"
    assert all(
        len(r["text"]) <= MAX_EXCERPT_CHARS
        or (len(r["text"]) == MAX_EXCERPT_CHARS + 2 and r["text"].endswith(" …"))
        for r in result["results"]
    )


def test_document_search_validation():
    assert search_documents("what is the")["status"] == "invalid_input"
    assert search_documents("x" * 201)["status"] == "invalid_input"
    assert search_documents("zirconium cryogenic turbine")["status"] == "not_found"


# --- Synthetic stores ---

def pdf_chunk(text, index=0):
    return DocumentChunk(
        chunk_id=f"X:p1:s{index}",
        text=text,
        source=SourceReference(file_name="x.pdf", document_id="X", page=1, section=str(index))
    )


def row_chunk(sheet, fields, row=2):
    return DocumentChunk(
        chunk_id=f"R:{sheet}:r{row}",
        text="; ".join(f"{k}: {v}" for k, v in fields.items()),
        source=SourceReference(file_name="r.xlsx", document_id="R", sheet=sheet, row=row),
        fields=fields
    )


def use_store(monkeypatch, module, chunks):
    store = DocumentStore(chunks)
    monkeypatch.setattr(module, "get_document_store", lambda: store)


def test_to_excerpt_truncates_only_beyond_the_cap():
    assert to_excerpt(pdf_chunk("a" * MAX_EXCERPT_CHARS)).text == "a" * MAX_EXCERPT_CHARS

    truncated = to_excerpt(pdf_chunk("a" * (MAX_EXCERPT_CHARS + 1))).text
    assert len(truncated) == MAX_EXCERPT_CHARS + 2
    assert truncated.endswith(" …")


def test_equipment_lookup_caps_matches_and_reports_omitted(monkeypatch):
    chunks = [pdf_chunk(f"P-204 note {i}", i) for i in range(MAX_TAG_MATCHES)]
    chunks += [row_chunk("Register", {"Tag": "P-204"}, row) for row in range(2, 5)]
    use_store(monkeypatch, equipment_tools, chunks)

    result = equipment_lookup("P-204")

    assert len(result["records"]) + len(result["excerpts"]) == MAX_TAG_MATCHES
    assert "3 further match(es) were omitted" in result["message"]
    assert "do not infer" in result["message"]


def test_equipment_lookup_truncates_long_field_values(monkeypatch):
    use_store(monkeypatch, equipment_tools, [row_chunk("Register", {"Tag": "P-204", "Note": "n" * 250})])

    note = equipment_lookup("P-204")["records"][0]["fields"]["Note"]

    assert len(note) == 202 and note.endswith(" …")


@pytest.mark.parametrize("bad_tag", ["ABCD-204", "P-20456", "P-" + "2" * 19, "P-٢٠٤", "P-２０４"])
def test_equipment_lookup_rejects_out_of_pattern_tags(bad_tag):
    assert equipment_lookup(bad_tag)["status"] == "invalid_input"


@pytest.mark.parametrize("bad_id", ["TQ-001", "TQ-00001", "TQ-٠٠٠١", "T" * 21])
def test_technical_query_lookup_rejects_out_of_pattern_ids(bad_id):
    assert technical_query_lookup(bad_id)["status"] == "invalid_input"


def test_technical_query_without_status_code_has_no_meaning(monkeypatch):
    use_store(monkeypatch, query_tools, [
        row_chunk("TQ_Register", {"TQ_ID": "TQ-0100", "Status": "Withdrawn"}),
        row_chunk("Status_Codes", {"Status": "Open", "Meaning": "Awaiting action."}),
    ])

    result = technical_query_lookup("TQ-0100")

    assert result["status"] == "found"
    assert result["status_meaning"] is None


def test_document_search_length_limit_applies_after_strip():
    assert search_documents("  " + "x" * 200 + "  ")["status"] != "invalid_input"
    assert search_documents("x" * 201)["status"] == "invalid_input"
