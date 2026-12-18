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

from document_engine.loaders import LOADERS, SIZE_LIMIT_MESSAGE, DocumentRejectedError
from schemas.document_models import DocumentChunk

logger = logging.getLogger(__name__)

MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024

# load_errors may be shown to users, so raw exception text is only logged.
READ_ERROR_MESSAGE = "File could not be read."
OUTSIDE_DIRECTORY_MESSAGE = "File is a link or lies outside the documents directory."

# Keeps tags, IDs and decimals intact: "p-204", "tq-0001", "3.1", "316l".
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")

STOP_WORDS = {
    "a",
    "about",
    "an",
    "and",
    "any",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "do",
    "does",
    "for",
    "from",
    "has",
    "have",
    "how",
    "in",
    "is",
    "it",
    "me",
    "of",
    "on",
    "or",
    "please",
    "show",
    "tell",
    "that",
    "the",
    "this",
    "to",
    "was",
    "what",
    "when",
    "where",
    "which",
    "who",
    "with",
}


def query_terms(text: str) -> list[str]:
    """Lowercase search terms with stop words removed."""
    return [
        token
        for token in TOKEN_PATTERN.findall(text.lower())
        if token not in STOP_WORDS
    ]


class DocumentStore:
    def __init__(
        self, chunks: list[DocumentChunk], load_errors: dict[str, str] | None = None
    ):
        self.chunks = chunks
        self.load_errors = load_errors or {}

        chunk_terms = [query_terms(chunk.text) for chunk in chunks]
        self._term_counts = [Counter(terms) for terms in chunk_terms]
        # Space-padded so phrase matching respects token boundaries.
        self._normalized_texts = [f" {' '.join(terms)} " for terms in chunk_terms]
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
            chunk
            for chunk in self.chunks
            if wanted in chunk.tags or pattern.search(chunk.text)
        ]

    def find_row(self, sheet: str, column: str, value: str) -> DocumentChunk | None:
        """First spreadsheet row on the sheet whose column equals the value (case-insensitive)."""
        wanted = value.strip().lower()

        for chunk in self.chunks:
            if (
                chunk.source.sheet == sheet
                and chunk.fields.get(column, "").lower() == wanted
            ):
                return chunk

        return None

    def search(self, query: str, limit: int = 5) -> list[tuple[DocumentChunk, float]]:
        term_list = query_terms(query)

        if not term_list:
            return []

        terms = set(term_list)
        total = len(self.chunks)
        phrase = f" {' '.join(term_list)} " if len(terms) > 1 else None
        scored = []

        for index, chunk in enumerate(self.chunks):
            counts = self._term_counts[index]
            score = sum(
                (1 + math.log(counts[term]))
                * math.log(1 + total / self._document_frequency[term])
                for term in terms
                if counts[term]
            )

            # Reward chunks containing the whole multi-term query as a phrase.
            if score and phrase and phrase in self._normalized_texts[index]:
                score *= 1.5

            if score > 0:
                scored.append((chunk, round(score, 3)))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:limit]


def build_document_store(directory: Path) -> DocumentStore:
    """
    Load every supported file at the top level of the directory.

    Unreadable files, symlinks and files resolving outside the directory are
    skipped and recorded in load_errors with a generic reason; the store only
    fails when the directory is missing or nothing at all could be loaded.
    """
    directory = Path(directory)

    if not directory.is_dir():
        raise RuntimeError(f"Documents directory not found: {directory}")

    root = directory.resolve()
    chunks = []
    load_errors = {}

    for path in sorted(directory.iterdir()):
        loader = LOADERS.get(path.suffix.lower())

        if loader is None:
            continue

        try:
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                load_errors[path.name] = OUTSIDE_DIRECTORY_MESSAGE
                logger.warning(
                    "Skipping %s: link or outside the documents directory", path.name
                )
                continue

            if not path.is_file():
                continue

            if path.stat().st_size > MAX_FILE_SIZE_BYTES:
                load_errors[path.name] = SIZE_LIMIT_MESSAGE
                logger.warning("Skipping %s: file too large", path.name)
                continue

            file_chunks = loader(path)
        except DocumentRejectedError as ex:
            load_errors[path.name] = str(ex)
            logger.warning("Skipping %s: %s", path.name, ex)
            continue
        except MemoryError:
            load_errors[path.name] = READ_ERROR_MESSAGE
            logger.warning("Skipping %s: out of memory while loading", path.name)
            continue
        except Exception as ex:
            load_errors[path.name] = READ_ERROR_MESSAGE
            logger.warning("Skipping %s: %s: %s", path.name, type(ex).__name__, ex)
            continue

        chunks.extend(file_chunks)
        logger.debug("Loaded %d chunks from %s", len(file_chunks), path.name)

    if not chunks:
        raise RuntimeError(f"No readable documents found in: {directory}")

    logger.info(
        "Document store ready: %d chunks, %d load errors", len(chunks), len(load_errors)
    )
    return DocumentStore(chunks, load_errors)


@lru_cache(maxsize=1)
def get_document_store() -> DocumentStore:
    """Shared store built from the configured documents directory on first use."""
    # document_settings needs no API settings, unlike config, so the engine and
    # the MCP server work without Claude credentials.
    from document_settings import get_documents_dir

    return build_document_store(get_documents_dir())
