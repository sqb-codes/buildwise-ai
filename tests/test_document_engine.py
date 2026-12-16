"""
Unit tests for the document engine, using the real OIC dataset as the oracle
(see documents/README_DATASET.md for the deliberate training conditions),
plus synthetic tmp_path files for loader and ingestion edge cases.
"""

import os
import zipfile

import pytest
from openpyxl import Workbook
from pypdf import PdfWriter

from document_engine import DocumentStore, build_document_store, loaders, query_terms
from document_engine import store as store_module
from document_engine.loaders import DocumentRejectedError, _split_sections, load_pdf, load_xlsx
from schemas.document_models import DocumentChunk, SourceReference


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


# --- Synthetic data (tmp_path) for loader and ingestion edge cases ---


def make_chunk(text, chunk_id="X:p1:s0"):
    return DocumentChunk(
        chunk_id=chunk_id,
        text=text,
        source=SourceReference(file_name="x.pdf", document_id="X", page=1)
    )


def write_xlsx(path, rows, title="Sheet1"):
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = title
    for row in rows:
        worksheet.append(row)
    workbook.save(path)
    return path


def good_xlsx(directory, name="good.xlsx"):
    return write_xlsx(directory / name, [["Tag", "Status"], ["P-204", "Open"]])


def test_find_by_tag_ignores_longer_or_prefixed_tags():
    store = DocumentStore([
        make_chunk("P-2045 U2-P-204 (P-204).", "a"),
        make_chunk("P-2045 U2-P-204", "b"),
        make_chunk("P-204.", "c"),
    ])

    assert [c.chunk_id for c in store.find_by_tag("P-204")] == ["a", "c"]


def test_phrase_bonus_respects_token_boundaries():
    store = DocumentStore([
        make_chunk("seal plan", "phrase"),
        make_chunk("plan seal", "reordered"),
        make_chunk("seal planx plan", "prefix"),
    ])
    scores = {chunk.chunk_id: score for chunk, score in store.search("seal plan")}

    assert scores["reordered"] == scores["prefix"]
    assert scores["phrase"] == pytest.approx(scores["reordered"] * 1.5, abs=0.01)


def test_single_term_query_gets_no_phrase_bonus():
    store = DocumentStore([make_chunk("seal", "a"), make_chunk("seal plan", "b")])
    scores = [score for _, score in store.search("seal")]

    assert scores[0] == scores[1]


def test_split_sections_removes_boilerplate_and_notice():
    page = (
        "ORION INDUSTRIAL COMPLEX | SYNTHETIC TRAINING DOCUMENT\n"
        "Pump Datasheet\n"
        "Document ID: X-1 Revision: A\n"
        "TRAINING DATA NOTICE\n"
        "Fictional data only.\n"
        "1. Scope\n"
        "Scope text\n"
        "Page 1"
    )

    assert _split_sections(page) == [
        (None, "Pump Datasheet\nDocument ID: X-1 Revision: A"),
        ("1", "1. Scope\nScope text"),
    ]


def test_split_sections_carries_section_to_next_page():
    page = "continued text\n2. Next\nmore text\nPage 2"

    assert _split_sections(page, "1") == [("1", "continued text"), ("2", "2. Next\nmore text")]


def test_load_pdf_cites_continuation_text_with_previous_section(monkeypatch, tmp_path):
    class FakePage:
        def __init__(self, text):
            self.text = text

        def extract_text(self):
            return self.text

    class FakeReader:
        is_encrypted = False

        def __init__(self, path):
            self.pages = [
                FakePage("Title\nDocument ID: X-1 Revision: A\n1. Scope\nfirst"),
                FakePage("second\n2. Design\nthird"),
            ]

    monkeypatch.setattr(loaders, "PdfReader", FakeReader)
    chunks = load_pdf(tmp_path / "doc.pdf")

    assert [c.source.citation for c in chunks] == [
        "X-1 Rev A, p.1", "X-1 Rev A §1, p.1", "X-1 Rev A §1, p.2", "X-1 Rev A §2, p.2"
    ]
    assert chunks[2].text == "second"


def test_load_xlsx_header_only_sheet_has_no_chunks(tmp_path):
    path = write_xlsx(tmp_path / "h.xlsx", [["Tag", "Status"]])

    assert load_xlsx(path) == []


def test_load_xlsx_skips_blank_rows_and_unnamed_columns(tmp_path):
    path = write_xlsx(tmp_path / "r.xlsx", [
        ["Tag", None, "Status"],
        ["P-204", "ignored", "Open"],
        [None, None, None],
        ["V-118", "ignored", "Closed"],
    ])
    chunks = load_xlsx(path)

    assert [c.source.row for c in chunks] == [2, 4]
    assert chunks[0].fields == {"Tag": "P-204", "Status": "Open"}


def test_load_xlsx_keeps_duplicate_headers(tmp_path):
    path = write_xlsx(tmp_path / "d.xlsx", [["Status", "Status", "Status (2)"], ["A", "B", "C"]])

    assert load_xlsx(path)[0].fields == {"Status": "A", "Status (2)": "B", "Status (2) (2)": "C"}


def test_load_xlsx_rejects_too_many_rows(monkeypatch, tmp_path):
    monkeypatch.setattr(loaders, "MAX_XLSX_ROWS_PER_SHEET", 2)
    path = write_xlsx(tmp_path / "big.xlsx", [["Tag"], ["A"], ["B"], ["C"]])

    with pytest.raises(DocumentRejectedError):
        load_xlsx(path)


def test_load_xlsx_rejects_too_many_chunks(monkeypatch, tmp_path):
    monkeypatch.setattr(loaders, "MAX_CHUNKS_PER_FILE", 1)
    path = write_xlsx(tmp_path / "many.xlsx", [["Tag"], ["A"], ["B"]])

    with pytest.raises(DocumentRejectedError):
        load_xlsx(path)


def test_store_loads_uppercase_extension(tmp_path):
    good_xlsx(tmp_path, "UPPER.XLSX")
    store = build_document_store(tmp_path)

    assert {c.source.file_name for c in store.chunks} == {"UPPER.XLSX"}
    assert store.load_errors == {}


def test_store_ignores_subfolders_and_unsupported_types(tmp_path):
    good_xlsx(tmp_path)
    (tmp_path / "notes.txt").write_text("unsupported")
    (tmp_path / "folder.pdf").mkdir()
    (tmp_path / "sub").mkdir()
    good_xlsx(tmp_path / "sub", "nested.xlsx")

    store = build_document_store(tmp_path)

    assert {c.source.file_name for c in store.chunks} == {"good.xlsx"}
    assert store.load_errors == {}


def test_store_records_oversized_file_generically(monkeypatch, tmp_path):
    good = good_xlsx(tmp_path)
    limit = good.stat().st_size
    (tmp_path / "huge.pdf").write_bytes(b"x" * (limit + 1))
    monkeypatch.setattr(store_module, "MAX_FILE_SIZE_BYTES", limit)

    store = build_document_store(tmp_path)

    assert store.load_errors == {"huge.pdf": "File exceeds the maximum supported size."}


def test_store_rejects_xlsx_zip_bomb(monkeypatch, tmp_path):
    good_xlsx(tmp_path)
    with zipfile.ZipFile(tmp_path / "bomb.xlsx", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("xl/worksheets/sheet1.xml", b"0" * 2_000_000)
    monkeypatch.setattr(loaders, "MAX_XLSX_UNCOMPRESSED_BYTES", 1_000_000)

    store = build_document_store(tmp_path)

    assert store.load_errors == {"bomb.xlsx": "File exceeds the maximum supported size."}


def test_store_skips_symlinks(tmp_path):
    good = good_xlsx(tmp_path)
    os.symlink(good, tmp_path / "link.xlsx")

    store = build_document_store(tmp_path)

    assert {c.source.file_name for c in store.chunks} == {"good.xlsx"}
    assert store.load_errors == {"link.xlsx": store_module.OUTSIDE_DIRECTORY_MESSAGE}


def test_store_records_corrupt_files_without_details(tmp_path):
    good_xlsx(tmp_path)
    (tmp_path / "broken.pdf").write_bytes(b"not a pdf")
    (tmp_path / "broken.xlsx").write_bytes(b"not a zip")

    store = build_document_store(tmp_path)

    assert store.load_errors == {
        "broken.pdf": "File could not be read.",
        "broken.xlsx": "File could not be read.",
    }
    assert not any(str(tmp_path) in message for message in store.load_errors.values())


def test_store_records_memory_error_generically(monkeypatch, tmp_path):
    good_xlsx(tmp_path)
    (tmp_path / "doc.pdf").write_bytes(b"%PDF")

    def out_of_memory(path):
        raise MemoryError

    monkeypatch.setitem(loaders.LOADERS, ".pdf", out_of_memory)
    store = build_document_store(tmp_path)

    assert store.load_errors == {"doc.pdf": "File could not be read."}


def test_store_records_encrypted_pdf(tmp_path):
    good_xlsx(tmp_path)
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.encrypt("secret")
    with open(tmp_path / "locked.pdf", "wb") as handle:
        writer.write(handle)

    with pytest.raises(ValueError, match="Encrypted"):
        load_pdf(tmp_path / "locked.pdf")
    assert build_document_store(tmp_path).load_errors == {"locked.pdf": "Encrypted PDFs are not supported."}
