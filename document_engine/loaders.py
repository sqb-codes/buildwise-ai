"""
Load OIC project documents into citable chunks.

1. PDFs are split into one chunk per numbered section per page
2. Spreadsheets produce one chunk per data row, keeping header-to-value fields
"""

import logging
import re
from pathlib import Path

from openpyxl import load_workbook
from pypdf import PdfReader

from schemas.document_models import DocumentChunk, SourceReference

logger = logging.getLogger(__name__)

HEADER_PATTERN = re.compile(r"Document ID:\s*(\S+)\s+Revision:\s*(\S+)")
SECTION_PATTERN = re.compile(r"^(\d+)\.\s+\S")

# Identification tables list the document's equipment as a label line followed
# by the tag, e.g. "Equipment tag\nP-204" (datasheet) or "Equipment\nP-204" (QA report).
SUBJECT_TAG_PATTERN = re.compile(r"^(?:Equipment tag|Equipment)\n([A-Z]{1,3}-\d{2,4})$", re.MULTILINE)

# Repeated on every page; excluded so it does not dominate search results.
BOILERPLATE_PATTERNS = (
    re.compile(r"^ORION INDUSTRIAL COMPLEX \| SYNTHETIC TRAINING DOCUMENT$"),
    re.compile(r"^Page \d+$"),
)
NOTICE_HEADING = "TRAINING DATA NOTICE"


def load_pdf(path: Path) -> list[DocumentChunk]:
    reader = PdfReader(path)

    if reader.is_encrypted:
        raise ValueError("Encrypted PDFs are not supported.")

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

    for page_number, text in enumerate(pages, start=1):
        if not text.strip():
            logger.warning("No extractable text on %s page %d", path.name, page_number)
            continue

        for section, section_text in _split_sections(text):
            source = SourceReference(
                file_name=path.name,
                document_id=document_id,
                revision=revision,
                page=page_number,
                section=section
            )
            chunks.append(DocumentChunk(
                chunk_id=f"{path.stem}:p{page_number}:s{section or 0}",
                text=section_text,
                source=source,
                tags=subject_tags
            ))

    return chunks


def _split_sections(page_text: str) -> list[tuple[str | None, str]]:
    """
    Split a page into (section number, text) pairs.

    Text before the first numbered heading (title and document header) is kept
    as an unnumbered section, minus the standard training notice.
    """
    sections = []
    current_section = None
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
    # read_only streams cells; data_only returns cached values, never formulas.
    workbook = load_workbook(path, read_only=True, data_only=True)

    try:
        chunks = []

        for worksheet in workbook.worksheets:
            rows = worksheet.iter_rows(values_only=True)
            header_row = next(rows, None)

            if not header_row:
                continue

            headers = [_cell_text(value) for value in header_row]

            for row_number, values in enumerate(rows, start=2):
                fields = {
                    header: _cell_text(value)
                    for header, value in zip(headers, values)
                    if header and _cell_text(value)
                }

                if not fields:
                    continue

                source = SourceReference(
                    file_name=path.name,
                    document_id=path.stem,
                    sheet=worksheet.title,
                    row=row_number
                )
                chunks.append(DocumentChunk(
                    chunk_id=f"{path.stem}:{worksheet.title}:r{row_number}",
                    text="; ".join(f"{key}: {value}" for key, value in fields.items()),
                    source=source,
                    fields=fields
                ))

        return chunks

    finally:
        workbook.close()


def _cell_text(value) -> str:
    return "" if value is None else str(value).strip()


LOADERS = {
    ".pdf": load_pdf,
    ".xlsx": load_xlsx
}
