"""
Load OIC project documents into citable chunks.

1. PDFs are split into one chunk per numbered section per page
2. Spreadsheets produce one chunk per data row, keeping header-to-value fields
"""

import logging
import re
import zipfile
from pathlib import Path

from openpyxl import load_workbook
from pypdf import PdfReader

from schemas.document_models import DocumentChunk, SourceReference

logger = logging.getLogger(__name__)

# OIC equipment tags look like P-204, V-118, ST-033, FL-072. Shared with the
# equipment lookup tool; [0-9] rather than \d so non-ASCII digits never match.
TAG_PATTERN = r"[A-Z]{1,3}-[0-9]{2,4}"

HEADER_PATTERN = re.compile(r"Document ID:\s*(\S+)\s+Revision:\s*(\S+)")
SECTION_PATTERN = re.compile(r"^(\d+)\.\s+\S")

# Identification tables list the document's equipment as a label line followed
# by the tag, e.g. "Equipment tag\nP-204" (datasheet) or "Equipment\nP-204" (QA report).
SUBJECT_TAG_PATTERN = re.compile(rf"^(?:Equipment tag|Equipment)\n({TAG_PATTERN})$", re.MULTILINE)

# Bound the work a single (possibly hostile) file can cause.
MAX_PDF_PAGES = 500
MAX_XLSX_ROWS_PER_SHEET = 10_000
MAX_CHUNKS_PER_FILE = 5_000
MAX_XLSX_UNCOMPRESSED_BYTES = 100 * 1024 * 1024

SIZE_LIMIT_MESSAGE = "File exceeds the maximum supported size."

# Repeated on every page; excluded so it does not dominate search results.
BOILERPLATE_PATTERNS = (
    re.compile(r"^ORION INDUSTRIAL COMPLEX \| SYNTHETIC TRAINING DOCUMENT$"),
    re.compile(r"^Page \d+$"),
)
NOTICE_HEADING = "TRAINING DATA NOTICE"


class DocumentRejectedError(ValueError):
    """A file deliberately refused by a loader; the message is safe to show."""


def load_pdf(path: Path) -> list[DocumentChunk]:
    reader = PdfReader(path)

    if reader.is_encrypted:
        raise DocumentRejectedError("Encrypted PDFs are not supported.")

    if len(reader.pages) > MAX_PDF_PAGES:
        raise DocumentRejectedError(SIZE_LIMIT_MESSAGE)

    pages = [page.extract_text() or "" for page in reader.pages]

    match = next(filter(None, (HEADER_PATTERN.search(text) for text in pages)), None)
    document_id = match.group(1) if match else path.stem
    revision = match.group(2) if match else None

    # Sections of an equipment-specific document (e.g. the MAWP row in a
    # datasheet) rarely repeat the tag, so the whole document carries it.
    subject_tags = sorted(set(SUBJECT_TAG_PATTERN.findall("\n".join(
        line.strip() for text in pages for line in text.splitlines()
    ))))

    chunks = []
    section = None

    for page_number, text in enumerate(pages, start=1):
        if not text.strip():
            logger.warning("No extractable text on %s page %d", path.name, page_number)
            continue

        sections = _split_sections(text, section)
        if sections:
            section = sections[-1][0]

        for section_number, section_text in sections:
            source = SourceReference(
                file_name=path.name,
                document_id=document_id,
                revision=revision,
                page=page_number,
                section=section_number
            )
            _append_chunk(chunks, DocumentChunk(
                chunk_id=f"{path.stem}:p{page_number}:s{section_number or 0}",
                text=section_text,
                source=source,
                tags=subject_tags
            ))

    return chunks


def _split_sections(
    page_text: str,
    carried_section: str | None = None
) -> list[tuple[str | None, str]]:
    """
    Split a page into (section number, text) pairs.

    Text before the page's first numbered heading belongs to carried_section,
    the last section of the previous page, so continuation text keeps its
    citation. On the first page that is the title and document header, kept
    as an unnumbered section minus the standard training notice.
    """
    sections = []
    current_section = carried_section
    current_lines = []
    in_notice = False

    for raw_line in page_text.splitlines():
        line = raw_line.strip()

        if not line or any(p.match(line) for p in BOILERPLATE_PATTERNS):
            continue

        heading = SECTION_PATTERN.match(line)

        if heading:
            if current_lines:
                sections.append((current_section, "\n".join(current_lines)))
            current_section = heading.group(1)
            current_lines = [line]
            in_notice = False
            continue

        # The notice sits between the document header and section 1.
        if line == NOTICE_HEADING:
            in_notice = True
        if not in_notice:
            current_lines.append(line)

    if current_lines:
        sections.append((current_section, "\n".join(current_lines)))

    return sections


def load_xlsx(path: Path) -> list[DocumentChunk]:
    _check_xlsx_archive(path)

    # read_only streams cells; data_only returns cached values, never formulas.
    workbook = load_workbook(path, read_only=True, data_only=True)

    try:
        chunks = []

        for worksheet in workbook.worksheets:
            rows = worksheet.iter_rows(values_only=True)
            header_row = next(rows, None)

            if not header_row:
                continue

            headers = _unique_headers(header_row)

            for row_number, values in enumerate(rows, start=2):
                if row_number > MAX_XLSX_ROWS_PER_SHEET + 1:
                    raise DocumentRejectedError(SIZE_LIMIT_MESSAGE)

                fields = {}
                for header, value in zip(headers, values):
                    text = _cell_text(value)
                    if header and text:
                        fields[header] = text

                if not fields:
                    continue

                source = SourceReference(
                    file_name=path.name,
                    document_id=path.stem,
                    sheet=worksheet.title,
                    row=row_number
                )
                _append_chunk(chunks, DocumentChunk(
                    chunk_id=f"{path.stem}:{worksheet.title}:r{row_number}",
                    text="; ".join(f"{key}: {value}" for key, value in fields.items()),
                    source=source,
                    fields=fields
                ))

        return chunks

    finally:
        workbook.close()


def _check_xlsx_archive(path: Path) -> None:
    """
    Reject zip bombs before openpyxl decompresses anything. zipfile stops
    reading each entry at its declared size, so the declared total is a real
    bound on what openpyxl can inflate.
    """
    try:
        with zipfile.ZipFile(path) as archive:
            total = sum(info.file_size for info in archive.infolist())
    except zipfile.BadZipFile as ex:
        raise ValueError("Not a valid XLSX archive.") from ex

    if total > MAX_XLSX_UNCOMPRESSED_BYTES:
        raise DocumentRejectedError(SIZE_LIMIT_MESSAGE)


def _unique_headers(header_row) -> list[str]:
    """Header texts, suffixing repeats ("Status (2)") so no column is overwritten."""
    headers = []
    seen = set()

    for value in header_row:
        header = _cell_text(value)

        if header:
            candidate, count = header, 1
            while candidate in seen:
                count += 1
                candidate = f"{header} ({count})"
            header = candidate
            seen.add(header)

        headers.append(header)

    return headers


def _append_chunk(chunks: list[DocumentChunk], chunk: DocumentChunk) -> None:
    if len(chunks) >= MAX_CHUNKS_PER_FILE:
        raise DocumentRejectedError(SIZE_LIMIT_MESSAGE)
    chunks.append(chunk)


def _cell_text(value) -> str:
    return "" if value is None else str(value).strip()


LOADERS = {
    ".pdf": load_pdf,
    ".xlsx": load_xlsx
}
