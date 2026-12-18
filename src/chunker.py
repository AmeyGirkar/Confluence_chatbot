"""Recursive text chunker for RAG document ingestion."""

from dataclasses import dataclass

from src.confluence_loader import ConfluenceDocument


@dataclass
class DocumentChunk:
    """A chunk of text with source metadata ready for vector indexing."""

    chunk_id: str
    text: str
    metadata: dict


def split_text(
    text: str, chunk_size: int = 1000, chunk_overlap: int = 200
) -> list[str]:
    """Split text into overlapping chunks preferring paragraph/line boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer splitting on paragraph, newline, or sentence/space boundary
            split_pos = -1
            for sep in ("\n\n", "\n", ". ", " "):
                candidate = cleaned.rfind(sep, start + chunk_size // 2, end)
                if candidate != -1:
                    split_pos = candidate + len(sep)
                    break
            if split_pos != -1 and split_pos > start:
                end = split_pos

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks


def chunk_document(
    document: ConfluenceDocument,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[DocumentChunk]:
    """Convert a ConfluenceDocument into indexed DocumentChunks."""
    header_prefix = f"Page Title: {document.title}\n"
    if document.space_name or document.space_key:
        space_label = document.space_name or document.space_key
        header_prefix += f"Space: {space_label}\n"

    pieces = split_text(
        document.content,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks: list[DocumentChunk] = []
    for idx, piece in enumerate(pieces):
        chunks.append(
            DocumentChunk(
                chunk_id=f"{document.page_id}::chunk_{idx}",
                text=f"{header_prefix}\n{piece}",
                metadata={
                    "page_id": document.page_id,
                    "title": document.title,
                    "url": document.url,
                    "space_key": document.space_key,
                    "space_name": document.space_name,
                    "version": document.version,
                    "last_updated": document.last_updated,
                    "chunk_index": idx,
                },
            )
        )
    return chunks
