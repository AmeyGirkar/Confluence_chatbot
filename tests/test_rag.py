"""Unit tests for the Confluence RAG pipeline components."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import chromadb
import pytest

from src.chunker import chunk_document, split_text
from src.confluence_loader import (
    ConfluenceDocument,
    ConfluenceLoader,
    extract_page_id,
    html_to_clean_text,
)
from src.rag_pipeline import (
    ConfluenceRAGPipeline,
    format_context,
    list_available_chat_models,
)
from src.vector_store import ConfluenceVectorStore, RetrievedChunk


class HashEmbeddingFunction(chromadb.EmbeddingFunction):
    """Deterministic lightweight embedding function for offline unit tests."""

    def __init__(self) -> None:
        pass

    @staticmethod
    def name() -> str:
        return "hash_test_embedding"

    def get_config(self) -> dict:
        return {}

    @staticmethod
    def build_from_config(config: dict) -> "HashEmbeddingFunction":
        return HashEmbeddingFunction()

    def __call__(self, input: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in input:
            lowered = text.lower()
            vec = [
                float(lowered.count("deploy") + lowered.count("pipeline")),
                float(lowered.count("database") + lowered.count("postgres")),
                float(lowered.count("onboarding") + lowered.count("access")),
                float(max(len(lowered), 1)),
            ]
            # Normalize to unit length so cosine similarity works cleanly
            norm = sum(v * v for v in vec) ** 0.5
            vectors.append([v / norm for v in vec])
        return vectors


def test_extract_page_id_variants():
    assert extract_page_id("12345678") == "12345678"
    assert (
        extract_page_id(
            "https://example.atlassian.net/wiki/spaces/ENG/pages/987654321/Deploy+Guide"
        )
        == "987654321"
    )
    assert (
        extract_page_id("https://confluence.internal/viewpage.action?pageId=555444")
        == "555444"
    )
    with pytest.raises(ValueError):
        extract_page_id("https://example.atlassian.net/wiki/spaces/ENG/overview")


def test_html_to_clean_text():
    html = """
    <h1>Deployment Runbook</h1>
    <p>Follow these steps:</p>
    <ul><li>Run migrations</li><li>Restart service</li></ul>
    <table><tr><th>Env</th><th>Branch</th></tr><tr><td>Prod</td><td>main</td></tr></table>
    <script>alert('ignore');</script>
    """
    text = html_to_clean_text(html)
    assert "# Deployment Runbook" in text
    assert "- Run migrations" in text
    assert "Prod | main" in text
    assert "alert" not in text


def test_split_text_and_chunk_document():
    body = ("Paragraph one about deployment.\n\n" * 15).strip()
    pieces = split_text(body, chunk_size=120, chunk_overlap=20)
    assert len(pieces) > 1
    assert all(len(p) <= 120 for p in pieces)

    doc = ConfluenceDocument(
        page_id="42",
        title="Deployment Guide",
        content=body,
        url="https://example.atlassian.net/wiki/pages/42",
        space_key="ENG",
        space_name="Engineering",
    )
    chunks = chunk_document(doc, chunk_size=120, chunk_overlap=20)
    assert len(chunks) == len(pieces)
    assert chunks[0].chunk_id == "42::chunk_0"
    assert "Page Title: Deployment Guide" in chunks[0].text
    assert chunks[0].metadata["url"] == doc.url


def test_confluence_loader_fetch_page():
    fake_payload = {
        "id": "101",
        "title": "Onboarding Checklist",
        "space": {"key": "HR", "name": "People"},
        "version": {"number": 3, "when": "2026-01-10T12:00:00.000Z"},
        "_links": {
            "base": "https://example.atlassian.net/wiki",
            "webui": "/spaces/HR/pages/101/Onboarding",
        },
        "body": {"storage": {"value": "<h2>Access</h2><p>Request VPN access.</p>"}},
    }
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = fake_payload
    mock_resp.raise_for_status.return_value = None

    with patch("src.confluence_loader.requests.get", return_value=mock_resp) as mock_get:
        loader = ConfluenceLoader(
            base_url="https://example.atlassian.net/wiki",
            username="user@example.com",
            api_token="secret",
        )
        doc = loader.fetch_page("101")

    assert doc.page_id == "101"
    assert doc.title == "Onboarding Checklist"
    assert "Request VPN access." in doc.content
    assert doc.url == "https://example.atlassian.net/wiki/spaces/HR/pages/101/Onboarding"
    mock_get.assert_called_once()


def test_confluence_loader_scoped_token_gateway_fallback():
    unauth_resp = MagicMock()
    unauth_resp.status_code = 401

    tenant_resp = MagicMock()
    tenant_resp.ok = True
    tenant_resp.json.return_value = {"cloudId": "cloud-123"}

    ok_resp = MagicMock()
    ok_resp.status_code = 200
    ok_resp.raise_for_status.return_value = None
    ok_resp.json.return_value = {
        "id": "589826",
        "title": "Scoped Token Page",
        "space": {"key": "ENG", "name": "Engineering"},
        "version": {"number": 1, "when": "2026-01-01T00:00:00.000Z"},
        "_links": {"webui": "/spaces/ENG/pages/589826/Scoped"},
        "body": {"storage": {"value": "<p>Hello from gateway</p>"}},
    }

    with patch(
        "src.confluence_loader.requests.get",
        side_effect=[unauth_resp, tenant_resp, ok_resp],
    ) as mock_get:
        loader = ConfluenceLoader(
            base_url="https://example.atlassian.net/wiki",
            username="user@example.com",
            api_token="ATATT_scoped",
        )
        doc = loader.fetch_page("589826")

    assert doc.page_id == "589826"
    assert doc.content == "Hello from gateway"
    assert doc.url == "https://example.atlassian.net/wiki/spaces/ENG/pages/589826/Scoped"
    assert mock_get.call_args_list[2].args[0] == (
        "https://api.atlassian.com/ex/confluence/cloud-123/wiki/rest/api/content/589826"
    )


def test_vector_store_and_rag_pipeline(tmp_path):
    store = ConfluenceVectorStore(
        persist_dir=str(tmp_path / "chroma"),
        collection_name="test_pages",
        embedding_function=HashEmbeddingFunction(),
    )

    mock_groq = MagicMock()
    mock_groq.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="Deployments run from the main pipeline [Source 1]."
                )
            )
        ]
    )

    pipeline = ConfluenceRAGPipeline(
        vector_store=store,
        groq_api_key="gsk_test_key",
        model="llama-3.3-70b-versatile",
        top_k=2,
        groq_client=mock_groq,
    )

    docs = [
        ConfluenceDocument(
            page_id="1",
            title="CI/CD Pipeline",
            content="Deployments happen automatically via the deploy pipeline on main.",
            url="https://example.atlassian.net/wiki/pages/1",
            space_key="ENG",
        ),
        ConfluenceDocument(
            page_id="2",
            title="Database Setup",
            content="Our primary database runs on Postgres 16.",
            url="https://example.atlassian.net/wiki/pages/2",
            space_key="ENG",
        ),
    ]
    stats = pipeline.ingest_documents(docs)
    assert stats == {"pages_ingested": 2, "chunks_indexed": 2}
    assert store.count_chunks() == 2
    assert len(store.list_indexed_pages()) == 2

    response = pipeline.answer("How does the deploy pipeline work?")
    assert "main pipeline" in response.answer
    assert len(response.sources) == 2
    mock_groq.chat.completions.create.assert_called_once()

    # Re-ingesting the same page replaces existing chunks cleanly
    updated_doc = ConfluenceDocument(
        page_id="1",
        title="CI/CD Pipeline",
        content="Updated deploy pipeline instructions.",
        url="https://example.atlassian.net/wiki/pages/1",
        space_key="ENG",
    )
    pipeline.ingest_documents([updated_doc])
    assert store.count_chunks() == 2

    store.clear()
    assert store.count_chunks() == 0


def test_format_context_and_missing_groq_key(tmp_path):
    store = ConfluenceVectorStore(
        persist_dir=str(tmp_path / "chroma_empty"),
        collection_name="empty_test",
        embedding_function=HashEmbeddingFunction(),
    )
    pipeline = ConfluenceRAGPipeline(vector_store=store, groq_api_key="")
    empty_resp = pipeline.answer("Anything?")
    assert "No Confluence pages are indexed" in empty_resp.answer

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        _ = pipeline.groq_client

    formatted = format_context(
        [
            RetrievedChunk(
                chunk_id="1::chunk_0",
                text="Sample text",
                metadata={"title": "Doc A", "url": "https://example.com", "space_key": "ENG"},
                distance=0.1,
            )
        ]
    )
    assert "[Source 1] Title: Doc A" in formatted
    assert "Sample text" in formatted


def test_list_available_chat_models_filters_non_chat():
    mock_client = MagicMock()
    mock_client.models.list.return_value = SimpleNamespace(
        data=[
            SimpleNamespace(id="whisper-large-v3", active=True),
            SimpleNamespace(id="llama-3.1-8b-instant", active=True),
            SimpleNamespace(id="qwen/qwen3-32b", active=True),
            SimpleNamespace(id="inactive-model", active=False),
            SimpleNamespace(id="meta-llama/llama-prompt-guard-2-22m", active=True),
        ]
    )
    models = list_available_chat_models("gsk_test", groq_client=mock_client)
    assert models == ["llama-3.1-8b-instant", "qwen/qwen3-32b"]
