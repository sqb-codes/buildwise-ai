"""
In-memory index over the OIC document chunks.

Provides exact tag/row lookups and keyword search. The dataset is small, so
TF-IDF style keyword scoring is used instead of embeddings; search() is the
only method that would change if a vector backend is added later.
"""

import logging
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from document_engine.loaders import LOADERS
from schemas.document_models import DocumentChunk

logger = logging.getLogger(__name__)

MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024

# Keeps tags, IDs and decimals intact: "p-204", "tq-0001", "3.1", "316l".
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")

STOP_WORDS = {
    "a", "about", "an", "and", "any", "are", "as", "at", "be", "by", "can",
    "do", "does", "for", "from", "has", "have", "how", "in", "is", "it",
    "me", "of", "on", "or", "please", "show", "tell", "that", "the", "this",
    "to", "was", "what", "when", "where", "which", "who", "with"
}


def query_terms(text: str) -> list[str]:
    """Lowercase search terms with stop words removed."""
    return [
        token for token in TOKEN_PATTERN.findall(text.lower())
        if token not in STOP_WORDS
    ]


class DocumentStore:

    def __init__(self, chunks: list[DocumentChunk], load_errors: dict[str, str] | None = None):
        self.chunks = chunks
        self.load_errors = load_errors or {}

        chunk_terms = [query_terms(chunk.text) for chunk in chunks]
        self._term_counts = [Counter(terms) for terms in chunk_terms]
        self._normalized_texts = [" ".join(terms) for terms in chunk_terms]
        document_frequency = Counter()
        for counts in self._term_counts:
            document_frequency.update(counts.keys())
        self._document_frequency = document_frequency

    def find_by_tag(self, tag: str) -> list[DocumentChunk]:
        """
        Chunks from documents about the tag, plus chunks that mention it as a
        whole token (P-204 does not match P-2045 or U2-P-204).
        """
        pattern = re.compile(rf"(?<![\w-]){re.escape(tag)}(?![\w-])", re.IGNORECASE)
        wanted = tag.upper()
        return [
            chunk for chunk in self.chunks
            if wanted in chunk.tags or pattern.search(chunk.text)
        ]

    def find_row(self, sheet: str, column: str, value: str) -> DocumentChunk | None:
        """First spreadsheet row on the sheet whose column equals the value (case-insensitive)."""
        wanted = value.strip().lower()

        for chunk in self.chunks:
            if chunk.source.sheet == sheet and chunk.fields.get(column, "").lower() == wanted:
                return chunk

        return None

    def search(self, query: str, limit: int = 5) -> list[tuple[DocumentChunk, float]]:
        terms = set(query_terms(query))

        if not terms:
            return []

        total = len(self.chunks)
        phrase = " ".join(query_terms(query))
        scored = []

        for index, chunk in enumerate(self.chunks):
            counts = self._term_counts[index]
            score = sum(
                (1 + math.log(counts[term])) * math.log(1 + total / self._document_frequency[term])
                for term in terms
                if counts[term]
            )

            # Reward chunks containing the whole query as a phrase.
            if score and phrase in self._normalized_texts[index]:
                score *= 1.5

            if score > 0:
                scored.append((chunk, round(score, 3)))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:limit]


def build_document_store(directory: Path) -> DocumentStore:
    """
    Load every supported file at the top level of the directory.

    Unreadable files are skipped and recorded in load_errors; the store only
    fails when the directory is missing or nothing at all could be loaded.
    """
    directory = Path(directory)

    if not directory.is_dir():
        raise RuntimeError(f"Documents directory not found: {directory}")

    chunks = []
    load_errors = {}

    for path in sorted(directory.iterdir()):
        loader = LOADERS.get(path.suffix.lower())

        if loader is None or not path.is_file():
            continue

        if path.stat().st_size > MAX_FILE_SIZE_BYTES:
            load_errors[path.name] = "File exceeds the maximum supported size."
            logger.warning("Skipping %s: file too large", path.name)
            continue

        try:
            file_chunks = loader(path)
        except Exception as ex:
            load_errors[path.name] = f"{type(ex).__name__}: {ex}"
            logger.warning("Skipping %s: %s", path.name, ex)
            continue

        chunks.extend(file_chunks)
        logger.debug("Loaded %d chunks from %s", len(file_chunks), path.name)

    if not chunks:
        raise RuntimeError(f"No readable documents found in: {directory}")

    logger.info("Document store ready: %d chunks, %d load errors", len(chunks), len(load_errors))
    return DocumentStore(chunks, load_errors)


@lru_cache(maxsize=1)
def get_document_store() -> DocumentStore:
    """Shared store built from config.DOCUMENTS_DIR on first use."""
    # Imported here so the engine itself does not require the API settings.
    from config import DOCUMENTS_DIR

    return build_document_store(DOCUMENTS_DIR)
