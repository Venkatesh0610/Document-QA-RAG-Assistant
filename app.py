"""Main entry point and orchestration logic for the RAG Document Q&A Assistant."""

from pathlib import Path
import streamlit as st

from ingestion import DOCUMENTS_DIR, get_rag_chunks
from rag_chain import DEFAULT_MODEL, build_rag_chain
from ui import (
    render_chat_dialog_ui,
    render_db_banner,
    render_download_button,
    render_header,
    render_package_details,
    render_pipeline_cards,
    render_upload_section,
)
from vector_store import create_vector_store, load_vector_store, save_vector_store

st.set_page_config(page_title="Document Q&A RAG Assistant", page_icon="⚡", layout="wide")

INDEX_DIR = Path("FAISS") / "current"
ALLOWED_EXTENSIONS = {".pdf", ".txt"}

DEFAULTS = {
    "vector_store": None,
    "rag_chain": None,
    "retriever": None,
    "chat_history": [],
    "chunk_count": 0,
    "source_names": [],
    "active_model": DEFAULT_MODEL,
    "db_load_checked": False,
    "db_loaded_notice": False,
    "db_load_error": None,
    "pipeline_states": ["idle", "idle", "idle", "idle"],
    "chat_window_open": False,
    "pending_chat_index": None,
}
for key, default in DEFAULTS.items():
    st.session_state.setdefault(key, default)


def index_exists(path: Path) -> bool:
    return (path / "index.faiss").is_file() and (path / "index.pkl").is_file()


def get_index_stats(store) -> tuple[int, list[str]]:
    docs = store.docstore._dict.values()
    sources = sorted({str(d.metadata.get("source", "Saved FAISS index")) for d in docs})
    return int(store.index.ntotal), sources


def create_initial_steps(model_name: str) -> list[dict]:
    return [
        {"title": "1. Retrieve Context", "detail": "Searching FAISS index for matching chunks...", "state": "running"},
        {"title": "2. Generate Answer", "detail": f"Calling Ollama ({model_name}) with context...", "state": "idle"},
        {"title": "3. Finalize Response", "detail": "Attaching answer and source citations...", "state": "idle"},
    ]


@st.cache_resource(show_spinner=False)
def load_cached_rag_bundle(index_dir_str: str, model_name: str, top_k: int = 4):
    """Cache the loaded FAISS store, RAG chain, retriever, and index stats."""
    store = load_vector_store(Path(index_dir_str))
    chain, retriever = build_rag_chain(store, model_name, top_k=top_k)
    count, sources = get_index_stats(store)
    return store, chain, retriever, count, sources


def save_uploaded_files(uploaded_files, target_dir: Path = DOCUMENTS_DIR) -> None:
    """Persist uploaded PDF/TXT files to documents/ for RAG ingestion."""
    target_dir.mkdir(parents=True, exist_ok=True)
    for f in uploaded_files:
        safe_name = Path(f.name).name
        if Path(safe_name).suffix.lower() not in ALLOWED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {safe_name}")
        (target_dir / safe_name).write_bytes(f.getvalue())


def initialize_saved_db() -> None:
    """Load an existing FAISS index once per session on startup."""
    if st.session_state.db_load_checked:
        return
    st.session_state.db_load_checked = True

    if not index_exists(INDEX_DIR):
        st.session_state.pipeline_states = ["idle", "idle", "idle", "idle"]
        return

    try:
        with st.spinner("⚙️ Loading saved knowledge base and pipeline status..."):
            store, chain, retriever, count, sources = load_cached_rag_bundle(
                str(INDEX_DIR), st.session_state.active_model, top_k=4
            )
        st.session_state.update(
            vector_store=store,
            rag_chain=chain,
            retriever=retriever,
            chunk_count=count,
            source_names=sources,
            pipeline_states=["cached", "cached", "cached", "cached"],
            db_loaded_notice=True,
            db_load_error=None,
        )
    except Exception as exc:
        st.session_state.pipeline_states = ["error", "idle", "idle", "idle"]
        st.session_state.db_load_error = str(exc)

def rebuild_knowledge_base(uploaded_files, model_name: str, top_k: int, pipeline_placeholder) -> None:
    """Save files, chunk documents, build FAISS index, and initialize the RAG chain."""
    clean_model = model_name.strip()
    if not clean_model:
        st.error("Please enter an Ollama model name.")
        return

    with st.status("⚡ Building knowledge base pipeline...", expanded=True) as status:
        try:
            st.write("Saving source files...")
            render_pipeline_cards(pipeline_placeholder, ["running", "idle", "idle", "idle"])
            if uploaded_files:
                save_uploaded_files(uploaded_files)

            st.write("Preparing document chunks...")
            render_pipeline_cards(pipeline_placeholder, ["complete", "running", "idle", "idle"])
            chunks = get_rag_chunks()
            if not chunks:
                raise ValueError("No chunks produced from documents.")

            st.write(f"Building FAISS index for {len(chunks)} chunks...")
            render_pipeline_cards(pipeline_placeholder, ["complete", "complete", "running", "idle"])
            new_store = create_vector_store(chunks)
            save_vector_store(new_store, INDEX_DIR)
            load_cached_rag_bundle.clear()

            st.write("Initializing RAG chain and retriever...")
            render_pipeline_cards(pipeline_placeholder, ["complete", "complete", "complete", "running"])
            chain, retriever = build_rag_chain(new_store, clean_model, top_k=top_k)

            completed_states = ["complete", "complete", "complete", "complete"]
            st.session_state.update(
                vector_store=new_store,
                rag_chain=chain,
                retriever=retriever,
                chunk_count=len(chunks),
                source_names=sorted({str(d.metadata.get("source", "Unknown source")) for d in chunks}),
                active_model=clean_model,
                chat_history=[],
                pending_chat_index=None,
                pipeline_states=completed_states,
                db_loaded_notice=False,
                db_load_error=None,
            )

            render_pipeline_cards(pipeline_placeholder, completed_states)
            status.update(label="✅ Knowledge base built successfully!", state="complete", expanded=False)
            st.success(f"Knowledge base updated with {len(chunks)} chunks!")
            st.rerun()
        except Exception as exc:
            st.session_state.pipeline_states = ["error", "idle", "idle", "idle"]
            render_pipeline_cards(pipeline_placeholder, st.session_state.pipeline_states)
            status.update(label="❌ Failed to build knowledge base", state="error", expanded=True)
            st.error(f"Could not build knowledge base: {exc}")


def process_pending_question() -> None:
    """Execute retrieval and LLM generation for a queued user question."""
    pending_index = st.session_state.pending_chat_index
    if pending_index is None or pending_index >= len(st.session_state.chat_history):
        return

    chat_item = st.session_state.chat_history[pending_index]
    steps = chat_item.get("steps") or create_initial_steps(st.session_state.active_model)
    chat_item["steps"] = steps

    try:
        source_docs = st.session_state.retriever.invoke(chat_item["question"])
        steps[0] = {
            "title": "1. Retrieve Context",
            "detail": f"Retrieved {len(source_docs)} matching chunk(s).",
            "state": "done",
        }
        steps[1]["state"] = "running"

        answer = st.session_state.rag_chain.invoke({"question": chat_item["question"]})
        steps[1] = {
            "title": "2. Generate Answer",
            "detail": f"Generated response via {st.session_state.active_model}.",
            "state": "done",
        }
        steps[2]["state"] = "running"

        chat_item["answer"] = str(answer)
        chat_item["sources"] = source_docs
        steps[2] = {
            "title": "3. Finalize Response",
            "detail": "Answer and sources ready.",
            "state": "done",
        }
        chat_item["status"] = "complete"
    except Exception as exc:
        for s in steps:
            if s["state"] == "running":
                s["state"] = "error"
                s["detail"] = str(exc)
        chat_item["answer"] = (
            f"❌ **Error generating answer.** Make sure Ollama is running (`ollama serve`) "
            f"and model `{st.session_state.active_model}` is installed.\n\n"
            f"**Details:** `{exc}`"
        )
        chat_item["status"] = "error"
    finally:
        st.session_state.pending_chat_index = None
    st.rerun()


@st.dialog("💬 Document Q&A Assistant", width="small")
def document_chat_window() -> None:
    def handle_submit() -> None:
        raw_q = st.session_state.dialog_input.strip()
        if not raw_q:
            return
        st.session_state.chat_history.append({
            "question": raw_q,
            "answer": "",
            "sources": [],
            "steps": create_initial_steps(st.session_state.active_model),
            "status": "pending",
        })
        st.session_state.pending_chat_index = len(st.session_state.chat_history) - 1
        st.session_state.dialog_input = ""

    def handle_clear() -> None:
        st.session_state.chat_history = []
        st.session_state.pending_chat_index = None
        st.session_state.dialog_input = ""

    def handle_close() -> None:
        st.session_state.chat_window_open = False
        st.rerun()

    is_ready = st.session_state.vector_store is not None and st.session_state.rag_chain is not None
    render_chat_dialog_ui(
        is_ready=is_ready,
        chunk_count=st.session_state.chunk_count,
        source_count=len(st.session_state.source_names),
        active_model=st.session_state.active_model,
        chat_history=st.session_state.chat_history,
        is_pending=st.session_state.pending_chat_index is not None,
        on_submit=handle_submit,
        on_clear=handle_clear,
        on_close=handle_close,
    )
    if is_ready:
        process_pending_question()


# ------------------------------------------------------------
# Main Page Execution Flow
# ------------------------------------------------------------
render_header()

st.markdown("### ⚙️ Pipeline status")
pipeline_placeholder = st.empty()

initialize_saved_db()
render_pipeline_cards(pipeline_placeholder, st.session_state.pipeline_states)
render_db_banner(
    is_ready=st.session_state.vector_store is not None,
    db_loaded_notice=st.session_state.db_loaded_notice,
    chunk_count=st.session_state.chunk_count,
    source_count=len(st.session_state.source_names),
    load_error=st.session_state.db_load_error,
)

uploaded_files, model_name, top_k, process_button = render_upload_section(st.session_state.active_model)
if process_button:
    rebuild_knowledge_base(uploaded_files, model_name, top_k, pipeline_placeholder)

render_package_details()

if st.button("💬", key="chat_launcher", help="Open document chat"):
    st.session_state.chat_window_open = True
    st.rerun()

if st.session_state.chat_window_open:
    document_chat_window()

render_download_button(st.session_state.chat_history)