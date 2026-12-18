"""RAG pipeline connecting ChromaDB retrieval with Groq LLM inference."""

from dataclasses import dataclass
from typing import Iterator, Optional

from groq import Groq

from src.chunker import chunk_document
from src.config import AVAILABLE_GROQ_MODELS
from src.confluence_loader import ConfluenceDocument, ConfluenceLoader
from src.vector_store import ConfluenceVectorStore, RetrievedChunk


NON_CHAT_MODEL_MARKERS = (
    "whisper",
    "tts",
    "playai",
    "prompt-guard",
    "llama-guard",
    "safeguard",
    "orpheus",
)


def list_available_chat_models(
    groq_api_key: str, groq_client: Optional[Groq] = None
) -> list[str]:
    """Fetch active chat-capable model IDs available for the given Groq API key."""
    key = groq_api_key.strip()
    if not key and groq_client is None:
        return list(AVAILABLE_GROQ_MODELS)

    try:
        client = groq_client if groq_client is not None else Groq(api_key=key)
        response = client.models.list()
        model_ids = [
            m.id
            for m in (getattr(response, "data", None) or [])
            if getattr(m, "id", None)
            and getattr(m, "active", True)
            and not any(marker in m.id.lower() for marker in NON_CHAT_MODEL_MARKERS)
        ]
        if model_ids:
            preferred = [m for m in AVAILABLE_GROQ_MODELS if m in model_ids]
            others = sorted(m for m in model_ids if m not in preferred)
            return preferred + others
    except Exception:
        pass

    return list(AVAILABLE_GROQ_MODELS)


SYSTEM_PROMPT = """You are a helpful AI assistant answering questions strictly using the retrieved reference context.

Rules:
1. Base your answer only on the provided context excerpts.
2. Do not mention source numbers, internal URLs, or page IDs in your reply.
3. If the provided context does not contain enough information to answer the question, state clearly that the available documentation does not cover that topic—do not fabricate facts.
4. Keep answers clear, accurate, and well-structured."""


@dataclass
class RAGResponse:
    """Complete RAG answer with retrieved source references."""

    answer: str
    sources: list[RetrievedChunk]


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks into a numbered prompt context block."""
    if not chunks:
        return "No relevant Confluence content was found in the vector database."

    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        title = chunk.metadata.get("title", "Untitled")
        url = chunk.metadata.get("url", "")
        space = chunk.metadata.get("space_key", "")
        header = f"[Source {idx}] Title: {title}"
        if space:
            header += f" | Space: {space}"
        if url:
            header += f" | URL: {url}"
        blocks.append(f"{header}\n{chunk.text}")

    return "\n\n---\n\n".join(blocks)


class ConfluenceRAGPipeline:
    """End-to-end RAG orchestrator: Confluence -> Vector DB -> Groq LLM."""

    def __init__(
        self,
        vector_store: ConfluenceVectorStore,
        groq_api_key: str,
        model: str = "llama-3.3-70b-versatile",
        top_k: int = 4,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        groq_client: Optional[Groq] = None,
    ) -> None:
        self.vector_store = vector_store
        self.groq_api_key = groq_api_key.strip()
        self.model = model
        self.top_k = top_k
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._groq_client = groq_client

    @property
    def groq_client(self) -> Groq:
        if self._groq_client is None:
            if not self.groq_api_key:
                raise ValueError(
                    "GROQ_API_KEY is missing. Enter your Groq API key in the sidebar or .env file."
                )
            self._groq_client = Groq(api_key=self.groq_api_key)
        return self._groq_client

    def ingest_documents(self, documents: list[ConfluenceDocument]) -> dict:
        """Chunk and index Confluence documents into ChromaDB."""
        total_chunks = 0
        ingested_pages = 0

        for doc in documents:
            if not doc.content.strip():
                continue
            chunks = chunk_document(
                doc,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
            total_chunks += self.vector_store.upsert_chunks(chunks)
            ingested_pages += 1

        return {"pages_ingested": ingested_pages, "chunks_indexed": total_chunks}

    def ingest_page(
        self, loader: ConfluenceLoader, page_id_or_url: str
    ) -> dict:
        """Fetch a single Confluence page and store its chunks in ChromaDB."""
        doc = loader.fetch_page(page_id_or_url)
        return self.ingest_documents([doc])

    def ingest_space(
        self, loader: ConfluenceLoader, space_key: str, max_pages: int = 50
    ) -> dict:
        """Fetch pages from a Confluence space and store them in ChromaDB."""
        docs = loader.fetch_space_pages(space_key, max_pages=max_pages)
        return self.ingest_documents(docs)

    def retrieve(self, question: str) -> list[RetrievedChunk]:
        """Retrieve relevant Confluence chunks for the given question."""
        return self.vector_store.query(question, top_k=self.top_k)

    def _build_messages(
        self,
        question: str,
        retrieved_chunks: list[RetrievedChunk],
        chat_history: Optional[list[dict]] = None,
    ) -> list[dict]:
        messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

        if chat_history:
            # Include recent turns so follow-up questions keep conversational context
            for msg in chat_history[-6:]:
                role = msg.get("role")
                content = msg.get("content", "")
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content})

        context_block = format_context(retrieved_chunks)
        user_prompt = (
            f"Confluence Context:\n{context_block}\n\n"
            f"User Question: {question}"
        )
        messages.append({"role": "user", "content": user_prompt})
        return messages

    def answer(
        self,
        question: str,
        chat_history: Optional[list[dict]] = None,
        temperature: float = 0.2,
    ) -> RAGResponse:
        """Run retrieval + Groq chat completion and return answer with sources."""
        retrieved = self.retrieve(question)
        if not retrieved:
            return RAGResponse(
                answer=(
                    "No Confluence pages are indexed in the vector database yet. "
                    "Please load one or more Confluence pages from the sidebar first."
                ),
                sources=[],
            )

        messages = self._build_messages(question, retrieved, chat_history)
        completion = self.groq_client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
        )
        reply = completion.choices[0].message.content or ""
        return RAGResponse(answer=reply, sources=retrieved)

    def stream_answer(
        self,
        question: str,
        chat_history: Optional[list[dict]] = None,
        temperature: float = 0.2,
    ) -> tuple[Iterator[str], list[RetrievedChunk]]:
        """Stream Groq tokens for a question and return retrieved sources."""
        retrieved = self.retrieve(question)
        if not retrieved:
            def empty_stream() -> Iterator[str]:
                yield (
                    "No Confluence pages are indexed in the vector database yet. "
                    "Please load one or more Confluence pages from the sidebar first."
                )

            return empty_stream(), []

        messages = self._build_messages(question, retrieved, chat_history)
        stream = self.groq_client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            stream=True,
        )

        def token_generator() -> Iterator[str]:
            for event in stream:
                if not event.choices:
                    continue
                delta = event.choices[0].delta
                if delta and delta.content:
                    yield delta.content

        return token_generator(), retrieved
