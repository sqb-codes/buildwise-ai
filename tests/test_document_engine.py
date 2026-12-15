"""
Unit tests for the document engine, using the real OIC dataset as the oracle
(see documents/README_DATASET.md for the deliberate training conditions).
"""

import pytest

from document_engine import build_document_store, query_terms


def test_all_documents_load_without_errors(document_store):
    file_names = {chunk.source.file_name for chunk in document_store.chunks}

    assert len(file_names) == 7
    assert document_store.load_errors == {}


def test_pdf_header_metadata_is_parsed(document_store):
    datasheet = [c for c in document_store.chunks if c.source.file_name == "02_Equipment_Datasheet.pdf"]

    assert {c.source.document_id for c in datasheet} == {"OIC-ME-DS-204"}
    assert {c.source.revision for c in datasheet} == {"A"}


def test_training_notice_and_footer_are_excluded(document_store):
    for chunk in document_store.chunks:
        assert "TRAINING DATA NOTICE" not in chunk.text
        assert "SYNTHETIC TRAINING DOCUMENT" not in chunk.text


def test_p204_mawp_is_in_datasheet_section_2(document_store):
    section = next(
        c for c in document_store.chunks
        if c.source.document_id == "OIC-ME-DS-204" and c.source.section == "2"
    )

    assert "Maximum allowable working pressure (MAWP)\n16\nbar(g)" in section.text
    assert section.source.citation == "OIC-ME-DS-204 Rev A §2, p.1"


def test_project_requirement_is_in_specification_section_3(document_store):
    citations = {c.source.citation: c.text for c in document_store.find_by_tag("P-204")}
    spec = citations["OIC-ENG-SP-001 Rev B §3, p.1"]

    assert "minimum 20 bar(g)" in spec.replace("\n", " ")


def test_st033_rating_is_missing_in_schedule(document_store):
    texts = " ".join(c.text for c in document_store.find_by_tag("ST-033"))

    assert "Rating not stated" in texts


def test_find_by_tag_is_case_insensitive_and_whole_token(document_store):
    assert document_store.find_by_tag("p-204") == document_store.find_by_tag("P-204")
    assert document_store.find_by_tag("P-20") == []


def test_find_row_returns_spreadsheet_fields(document_store):
    row = document_store.find_row("Material_Register", "Item_ID", "mat-001")

    assert row.fields["Tag"] == "P-204"
    assert row.fields["Status"] == "Pending"
    assert row.source.citation == "04_Material_Requirements / Material_Register row 2"


def test_find_row_returns_none_when_absent(document_store):
    assert document_store.find_row("TQ_Register", "TQ_ID", "TQ-9999") is None


def test_search_ranks_relevant_sections(document_store):
    results = document_store.search("vendor drawing reference", limit=5)
    citations = [chunk.source.citation for chunk, _ in results]

    assert "OIC-ME-DS-204 Rev A §3, p.1" in citations
    assert all(score > 0 for _, score in results)
    assert [s for _, s in results] == sorted((s for _, s in results), reverse=True)


def test_search_with_only_stop_words_returns_nothing(document_store):
    assert document_store.search("what is the") == []


def test_query_terms_keeps_tags_and_drops_stop_words():
    assert query_terms("What is the MAWP of P-204?") == ["mawp", "p-204"]


def test_missing_directory_raises(tmp_path):
    with pytest.raises(RuntimeError, match="not found"):
        build_document_store(tmp_path / "missing")


def test_directory_without_documents_raises(tmp_path):
    (tmp_path / "notes.txt").write_text("not a supported file")

    with pytest.raises(RuntimeError, match="No readable documents"):
        build_document_store(tmp_path)


def test_corrupt_file_is_skipped_and_recorded(tmp_path, document_store):
    import shutil
    from config import DOCUMENTS_DIR

    shutil.copy(DOCUMENTS_DIR / "02_Equipment_Datasheet.pdf", tmp_path)
    (tmp_path / "broken.pdf").write_bytes(b"not a pdf")

    store = build_document_store(tmp_path)

    assert "broken.pdf" in store.load_errors
    assert {c.source.file_name for c in store.chunks} == {"02_Equipment_Datasheet.pdf"}


def test_equipment_documents_are_tagged_with_their_subject(document_store):
    datasheet_tags = {
        tuple(c.tags) for c in document_store.chunks
        if c.source.document_id == "OIC-ME-DS-204"
    }
    spec_tags = {
        tuple(c.tags) for c in document_store.chunks
        if c.source.document_id == "OIC-ENG-SP-001"
    }

    assert datasheet_tags == {("P-204",)}
    assert spec_tags == {()}


def test_find_by_tag_includes_sections_without_the_literal_tag(document_store):
    citations = {c.source.citation for c in document_store.find_by_tag("P-204")}

    assert "OIC-ME-DS-204 Rev A §2, p.1" in citations
    assert "OIC-ME-DS-204 Rev A §3, p.1" in citations
