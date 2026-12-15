"""
BuildWise AI - Document search tool

Keyword search across all OIC documents, returning cited excerpts.
"""

from document_engine import get_document_store, query_terms
from schemas.document_models import DocumentChunk, DocumentExcerpt, DocumentSearchResult

MAX_QUERY_CHARS = 200
MAX_RESULTS = 5

# Caps tool output so large sections do not flood Claude's context.
MAX_EXCERPT_CHARS = 800


def to_excerpt(chunk: DocumentChunk, score: float | None = None) -> DocumentExcerpt:
    text = chunk.text
    if len(text) > MAX_EXCERPT_CHARS:
        text = text[:MAX_EXCERPT_CHARS].rstrip() + " …"

    return DocumentExcerpt(text=text, source=chunk.source, score=score)


def search_documents(search_query: str) -> dict:
    query = search_query.strip()

    if len(query) > MAX_QUERY_CHARS:
        return DocumentSearchResult(
            status="invalid_input",
            search_query=query[:50],
            message=f"Search query must be at most {MAX_QUERY_CHARS} characters."
        ).model_dump()

    if not query_terms(query):
        return DocumentSearchResult(
            status="invalid_input",
            search_query=query,
            message="Search query must contain at least one meaningful term."
        ).model_dump()

    matches = get_document_store().search(query, limit=MAX_RESULTS)

    if not matches:
        return DocumentSearchResult(
            status="not_found",
            search_query=query,
            message=(
                "No matching content found in the OIC documents. "
                "Report this as missing information; do not infer values."
            )
        ).model_dump()

    return DocumentSearchResult(
        status="found",
        search_query=query,
        message=f"{len(matches)} matching excerpt(s), most relevant first.",
        results=[to_excerpt(chunk, score) for chunk, score in matches]
    ).model_dump()
