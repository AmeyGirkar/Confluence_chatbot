"""Clean Streamlit chat interface backed by ChromaDB and Groq."""

import hashlib
import re

import streamlit as st

from src.config import AVAILABLE_GROQ_MODELS, AppConfig
from src.confluence_loader import ConfluenceLoader
from src.rag_pipeline import ConfluenceRAGPipeline, list_available_chat_models
from src.vector_store import ConfluenceVectorStore


st.set_page_config(
    page_title="AI Knowledge Assistant",
    page_icon="💬",
    layout="centered",
)


@st.cache_resource
def get_vector_store(persist_dir: str, collection_name: str) -> ConfluenceVectorStore:
    """Cache the ChromaDB vector store instance across Streamlit reruns."""
    return ConfluenceVectorStore(
        persist_dir=persist_dir,
        collection_name=collection_name,
    )


@st.cache_data(ttl=300, show_spinner=False)
def get_available_models(api_key_hash: str, api_key: str) -> list[str]:
    """Fetch active chat models available to the configured Groq API key."""
    _ = api_key_hash
    return list_available_chat_models(api_key)


def ensure_knowledge_base_loaded(
    config: AppConfig,
    vector_store: ConfluenceVectorStore,
    pipeline: ConfluenceRAGPipeline,
) -> None:
    """If the vector store is empty, silently ingest any pages/space configured in .env."""
    if vector_store.count_chunks() > 0:
        return

    page_entries = [
        item.strip()
        for item in re.split(r"[\n,]+", config.confluence_page_ids)
        if item.strip()
    ]
    space_key = config.confluence_space_key.strip()

    if not config.confluence_url or (not page_entries and not space_key):
        return

    loader = ConfluenceLoader(
        base_url=config.confluence_url,
        username=config.confluence_username,
        api_token=config.confluence_api_token,
    )
    for entry in page_entries:
        pipeline.ingest_page(loader, entry)
    if space_key:
        pipeline.ingest_space(loader, space_key)


def main() -> None:
    config = AppConfig.from_env()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    model_options = (
        get_available_models(
            hashlib.sha256(config.groq_api_key.encode()).hexdigest(),
            config.groq_api_key,
        )
        if config.groq_api_key
        else list(AVAILABLE_GROQ_MODELS)
    )
    default_model_idx = (
        model_options.index(config.groq_model)
        if config.groq_model in model_options
        else 0
    )

    st.title("💬 AI Knowledge Assistant")
    model_col, action_col = st.columns([4, 1])
    with model_col:
        active_model = st.selectbox(
            "Model",
            options=model_options,
            index=default_model_idx,
            label_visibility="collapsed",
        )
    with action_col:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    vector_store = get_vector_store(
        config.chroma_persist_dir,
        config.chroma_collection_name,
    )

    pipeline = ConfluenceRAGPipeline(
        vector_store=vector_store,
        groq_api_key=config.groq_api_key,
        model=active_model,
        top_k=config.top_k,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )

    if vector_store.count_chunks() == 0 and (
        config.confluence_page_ids or config.confluence_space_key
    ):
        try:
            with st.spinner("Preparing knowledge base..."):
                ensure_knowledge_base_loaded(config, vector_store, pipeline)
        except Exception:
            st.error("Unable to load the knowledge base. Check your backend configuration.")

    # Render existing chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    if prompt := st.chat_input("Ask a question..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            if vector_store.count_chunks() == 0:
                warning_msg = (
                    "The knowledge base is currently empty. "
                    "Please index documents first via `ingest.py` or `.env`."
                )
                st.warning(warning_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": warning_msg}
                )
            elif not config.groq_api_key:
                error_msg = "Backend LLM configuration is missing. Please set `GROQ_API_KEY` in `.env`."
                st.error(error_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_msg}
                )
            else:
                try:
                    history = [
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state.messages[:-1]
                    ]
                    token_stream, _ = pipeline.stream_answer(
                        question=prompt,
                        chat_history=history,
                    )
                    full_reply = st.write_stream(token_stream)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": full_reply}
                    )
                except Exception:
                    err_text = "Sorry, something went wrong while generating a response."
                    st.error(err_text)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": err_text}
                    )


if __name__ == "__main__":
    main()
