"""Configuration management for the Confluence RAG chatbot."""

from dataclasses import dataclass
import os
from dotenv import load_dotenv

load_dotenv()


AVAILABLE_GROQ_MODELS = [
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "qwen/qwen3-32b",
]


@dataclass
class AppConfig:
    """Application settings loaded from environment variables or UI overrides."""

    groq_api_key: str = ""
    groq_model: str = "llama-3.1-8b-instant"
    confluence_url: str = ""
    confluence_username: str = ""
    confluence_api_token: str = ""
    confluence_page_ids: str = ""
    confluence_space_key: str = ""
    chroma_persist_dir: str = "./chroma_db"
    chroma_collection_name: str = "confluence_pages"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 4

    @classmethod
    def from_env(cls) -> "AppConfig":
        """Create an AppConfig instance from environment variables."""
        load_dotenv(override=True)
        return cls(
            groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
            groq_model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip(),
            confluence_url=os.getenv("CONFLUENCE_URL", "").strip().rstrip("/"),
            confluence_username=os.getenv("CONFLUENCE_USERNAME", "").strip(),
            confluence_api_token=os.getenv("CONFLUENCE_API_TOKEN", "").strip(),
            confluence_page_ids=os.getenv("CONFLUENCE_PAGE_IDS", "").strip(),
            confluence_space_key=os.getenv("CONFLUENCE_SPACE_KEY", "").strip(),
            chroma_persist_dir=os.getenv("CHROMA_PERSIST_DIR", "./chroma_db").strip(),
            chroma_collection_name=os.getenv(
                "CHROMA_COLLECTION_NAME", "confluence_pages"
            ).strip(),
        )
