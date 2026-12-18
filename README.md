# Confluence RAG Chatbot (ChromaDB + Groq + Streamlit)

An AI RAG application that reads Confluence pages via the Confluence REST API, chunks and stores their embeddings in a persistent **ChromaDB** vector database, and answers questions in a **Streamlit** chat interface using the **Groq API**.

## Architecture

![Confluence RAG Chatbot Architecture](assets/architecture.jpg)

1. **Confluence Loader (`src/confluence_loader.py`)**: Fetches pages by ID, URL, or Space Key from Confluence Cloud or Server/Data Center and converts Confluence storage HTML into structured plain text.
2. **Text Chunker (`src/chunker.py`)**: Splits documents into overlapping, boundary-aware chunks with page title, space, and URL metadata.
3. **Vector Store (`src/vector_store.py`)**: Persists document chunks and embeddings in ChromaDB (`./chroma_db`), supporting upsert, retrieval, page listing, and reset.
4. **RAG Pipeline (`src/rag_pipeline.py`)**: Retrieves top-K matching Confluence chunks and queries **Groq** (`GROQ_API_KEY`) to produce grounded, cited answers.
5. **Chat UI (`app.py`)**: Clean Streamlit chat interface with a Model dropdown, streaming responses, and a Clear Chat button (configured via `.env`).

## Quick Start

1. **Create a virtual environment & install dependencies**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure environment variables**

   ```bash
   cp .env.example .env
   ```

   Edit `.env` and fill in:
   - `GROQ_API_KEY` (from https://console.groq.com/keys)
   - `CONFLUENCE_URL` (e.g. `https://your-domain.atlassian.net/wiki`)
   - `CONFLUENCE_USERNAME` (your Atlassian email for Cloud; leave empty if using a Server/DC Bearer PAT)
   - `CONFLUENCE_API_TOKEN` (Atlassian API token or PAT)
   - `CONFLUENCE_PAGE_IDS` (optional comma-separated page IDs or full page URLs, e.g. `https://your-domain.atlassian.net/wiki/spaces/<SPACE_KEY>/pages/589826/New+Hire+Access+Support+Guide`)
   - `CONFLUENCE_SPACE_KEY` (optional space key to ingest all pages in a space)

3. **Ingest Confluence data into ChromaDB**

   ```bash
   # Option A: Ingest using CONFLUENCE_PAGE_IDS / CONFLUENCE_SPACE_KEY from .env
   python ingest.py

   # Option B: Ingest a specific page by full Confluence URL
   python ingest.py --pages "https://your-domain.atlassian.net/wiki/spaces/<SPACE_KEY>/pages/589826/New+Hire+Access+Support+Guide"

   # Option C: Ingest by numeric Page ID (or multiple IDs)
   python ingest.py --pages 589826

   # Option D: Clear existing vectors first, then re-ingest
   python ingest.py --clear --pages 589826

   # Option E: Ingest all pages from a Confluence Space
   python ingest.py --space ENG --max-pages 50
   ```

   *(If `chroma_db/` is empty and `CONFLUENCE_PAGE_IDS` or `CONFLUENCE_SPACE_KEY` is set in `.env`, `streamlit run app.py` will also auto-ingest on startup.)*

4. **Run the Streamlit chat app**

   ```bash
   streamlit run app.py
   ```

## Output

![Confluence RAG Chatbot Output](image.png)

## Running Tests

```bash
pytest
```
