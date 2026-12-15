"""
Unit tests for the BuildWise tool handlers against the real OIC dataset.
"""

from schemas.document_models import (
    DocumentSearchResult,
    EquipmentLookupResult,
    TechnicalQueryResult
)
from tools.document_tools import MAX_EXCERPT_CHARS, search_documents
from tools.equipment_tools import equipment_lookup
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
    assert all(len(r["text"]) <= MAX_EXCERPT_CHARS + 2 for r in result["results"])


def test_document_search_validation():
    assert search_documents("what is the")["status"] == "invalid_input"
    assert search_documents("x" * 201)["status"] == "invalid_input"
    assert search_documents("zirconium cryogenic turbine")["status"] == "not_found"
