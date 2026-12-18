# Confluence RAG Chatbot (ChromaDB + Groq + Streamlit)

An AI RAG application that reads Confluence pages via the Confluence REST API, chunks and stores their embeddings in a persistent **ChromaDB** vector database, and answers questions in a **Streamlit** chat interface using the **Groq API**.

## Architecture

1. **Confluence Loader (`src/confluence_loader.py`)**: Fetches pages by ID, URL, or Space Key from Confluence Cloud or Server/Data Center and converts Confluence storage HTML into structured plain text.
2. **Text Chunker (`src/chunker.py`)**: Splits documents into overlapping, boundary-aware chunks with page title, space, and URL metadata.
3. **Vector Store (`src/vector_store.py`)**: Persists document chunks and embeddings in ChromaDB (`./chroma_db`), supporting upsert, retrieval, page listing, and reset.
4. **RAG Pipeline (`src/rag_pipeline.py`)**: Retrieves top-K matching Confluence chunks and queries **Groq** (`GROQ_API_KEY`) to produce grounded, cited answers.
5. **Chat UI (`app.py`)**: Streamlit chat interface with streaming responses, expandable cited sources, and sidebar controls for Confluence ingestion and Groq settings.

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

3. **Run ingestion (optional if `CONFLUENCE_PAGE_IDS` is set in `.env`)**

   ```bash
   python ingest.py
   python ingest.py --pages 589826
   # or ingest a space:
   python ingest.py --space ENG
   ```

4. **Run the Streamlit chat app**

   ```bash
   streamlit run app.py
   ```

## Running Tests

```bash
pytest
```
