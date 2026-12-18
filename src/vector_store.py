"""ChromaDB vector store wrapper for Confluence document chunks."""

from dataclasses import dataclass
from functools import cached_property
import os
from typing import Any, Optional

import chromadb

from src.chunker import DocumentChunk


def _build_default_embedding_function() -> Optional[chromadb.EmbeddingFunction]:
    """Return a Chroma default embedding function compatible with tokenizers 0.x and 1.x."""
    try:
        import tokenizers
    except ImportError:
        return None

    if hasattr(tokenizers.Tokenizer, "enable_truncation"):
        return None

    from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

    class _CompatONNXMiniLM(ONNXMiniLM_L6_V2):
        @cached_property
        def tokenizer(self) -> Any:
            tok_path = os.path.join(
                self.DOWNLOAD_PATH, self.EXTRACTED_FOLDER_NAME, "tokenizer.json"
            )
            tok = tokenizers.Tokenizer.from_file(tok_path)
            tok.truncation = tokenizers.Truncation(max_length=self.max_tokens())
            tok.padding = tokenizers.Padding(
                pad_id=0, pad_token="[PAD]", length=self.max_tokens()
            )
            return tok.compile()

    class _CompatDefaultEmbeddingFunction(chromadb.EmbeddingFunction):
        def __init__(self) -> None:
            self._delegate = _CompatONNXMiniLM()

        def __call__(self, input: list[str]) -> list[Any]:
            return self._delegate(input)

        @staticmethod
        def name() -> str:
            return "default"

        def get_config(self) -> dict:
            return {}

        @staticmethod
        def build_from_config(config: dict) -> "_CompatDefaultEmbeddingFunction":
            return _CompatDefaultEmbeddingFunction()

        def max_tokens(self) -> int:
            return 256

    return _CompatDefaultEmbeddingFunction()


@dataclass
class RetrievedChunk:
    """A retrieved chunk with similarity distance and metadata."""

    chunk_id: str
    text: str
    metadata: dict
    distance: float


class ConfluenceVectorStore:
    """Persistent ChromaDB store for Confluence page embeddings."""

    def __init__(
        self,
        persist_dir: str = "./chroma_db",
        collection_name: str = "confluence_pages",
        embedding_function: Optional[object] = None,
    ) -> None:
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.embedding_function = (
            embedding_function
            if embedding_function is not None
            else _build_default_embedding_function()
        )
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self._get_or_create_collection()

    def _get_or_create_collection(self):
        collection_kwargs = {
            "name": self.collection_name,
            "metadata": {"hnsw:space": "cosine"},
        }
        if self.embedding_function is not None:
            collection_kwargs["embedding_function"] = self.embedding_function
        return self.client.get_or_create_collection(**collection_kwargs)

    def upsert_chunks(self, chunks: list[DocumentChunk]) -> int:
        """Replace chunks for affected pages and upsert new chunks."""
        if not chunks:
            return 0

        page_ids = {
            chunk.metadata.get("page_id")
            for chunk in chunks
            if chunk.metadata.get("page_id")
        }
        for page_id in page_ids:
            self.delete_page(page_id)

        self.collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            metadatas=[chunk.metadata for chunk in chunks],
        )
        return len(chunks)

    def query(self, query_text: str, top_k: int = 4) -> list[RetrievedChunk]:
        """Retrieve top-k most relevant chunks for a user query."""
        total = self.collection.count()
        if total == 0 or not query_text.strip():
            return []

        n_results = min(top_k, total)
        results = self.collection.query(
            query_texts=[query_text],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        ids = results.get("ids", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for chunk_id, doc, meta, dist in zip(ids, documents, metadatas, distances):
            retrieved.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    text=doc,
                    metadata=meta or {},
                    distance=float(dist),
                )
            )
        return retrieved

    def delete_page(self, page_id: str) -> None:
        """Delete all stored chunks belonging to a Confluence page ID."""
        if not page_id or self.collection.count() == 0:
            return
        self.collection.delete(where={"page_id": page_id})

    def clear(self) -> None:
        """Clear the entire collection and recreate it."""
        self.client.delete_collection(name=self.collection_name)
        self.collection = self._get_or_create_collection()

    def count_chunks(self) -> int:
        """Return total number of stored chunks."""
        return self.collection.count()

    def list_indexed_pages(self) -> list[dict]:
        """Summarize unique Confluence pages currently indexed in ChromaDB."""
        total = self.collection.count()
        if total == 0:
            return []

        records = self.collection.get(include=["metadatas"])
        pages: dict[str, dict] = {}
        for meta in records.get("metadatas", []) or []:
            if not meta:
                continue
            page_id = str(meta.get("page_id", "unknown"))
            if page_id not in pages:
                pages[page_id] = {
                    "page_id": page_id,
                    "title": meta.get("title", "Untitled"),
                    "space_key": meta.get("space_key", ""),
                    "url": meta.get("url", ""),
                    "chunk_count": 0,
                }
            pages[page_id]["chunk_count"] += 1

        return sorted(pages.values(), key=lambda p: p["title"].lower())
