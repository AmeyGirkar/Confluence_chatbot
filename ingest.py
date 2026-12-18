"""CLI utility to ingest Confluence pages into ChromaDB using .env settings."""

import argparse
import re

from src.config import AppConfig
from src.confluence_loader import ConfluenceLoader
from src.rag_pipeline import ConfluenceRAGPipeline
from src.vector_store import ConfluenceVectorStore


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest Confluence pages into the local ChromaDB vector store."
    )
    parser.add_argument(
        "--pages",
        nargs="+",
        help="Confluence page IDs or URLs (overrides CONFLUENCE_PAGE_IDS in .env).",
    )
    parser.add_argument(
        "--space",
        help="Confluence space key to ingest (overrides CONFLUENCE_SPACE_KEY in .env).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=50,
        help="Maximum pages to fetch when ingesting a space (default: 50).",
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Clear the vector database before ingesting.",
    )
    args = parser.parse_args()

    config = AppConfig.from_env()
    vector_store = ConfluenceVectorStore(
        persist_dir=config.chroma_persist_dir,
        collection_name=config.chroma_collection_name,
    )

    if args.clear:
        vector_store.clear()
        print("Cleared existing ChromaDB collection.")

    page_entries = args.pages or [
        item.strip()
        for item in re.split(r"[\n,]+", config.confluence_page_ids)
        if item.strip()
    ]
    space_key = (args.space or config.confluence_space_key).strip()

    if not page_entries and not space_key:
        print(
            "Nothing to ingest. Pass --pages / --space or set "
            "CONFLUENCE_PAGE_IDS / CONFLUENCE_SPACE_KEY in .env."
        )
        return

    loader = ConfluenceLoader(
        base_url=config.confluence_url,
        username=config.confluence_username,
        api_token=config.confluence_api_token,
    )
    pipeline = ConfluenceRAGPipeline(
        vector_store=vector_store,
        groq_api_key=config.groq_api_key,
        model=config.groq_model,
        top_k=config.top_k,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )

    total_pages = 0
    total_chunks = 0

    for entry in page_entries:
        stats = pipeline.ingest_page(loader, entry)
        total_pages += stats["pages_ingested"]
        total_chunks += stats["chunks_indexed"]

    if space_key:
        stats = pipeline.ingest_space(loader, space_key, max_pages=args.max_pages)
        total_pages += stats["pages_ingested"]
        total_chunks += stats["chunks_indexed"]

    print(f"Indexed {total_pages} page(s) ({total_chunks} chunks) into ChromaDB.")


if __name__ == "__main__":
    main()
