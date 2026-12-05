"""UI styling and rendering components for the RAG Document Q&A Assistant."""

from collections.abc import Callable
import streamlit as st

CUSTOM_CSS = r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700&family=Syne:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:#f5f7fb;color:#1f2937;}
.block-container {max-width:1200px;padding-top:28px;padding-bottom:90px;}
#MainMenu,footer,header {visibility:hidden;}
.hero {text-align:center;padding:28px 20px 25px;}
.hero-eyebrow {display:inline-block;font-family:'DM Mono',monospace;font-size:12px;letter-spacing:1.5px;text-transform:uppercase;padding:7px 16px;border:1px solid #dbeafe;border-radius:50px;background:#eff6ff;color:#2563eb;margin-bottom:16px;}
.hero h1 {font-family:'Syne',sans-serif;font-size:clamp(36px,5vw,58px);font-weight:800;line-height:1.1;margin:0;color:#172554;}
.hero h1 span {color:#2563eb;}
.hero-sub {max-width:740px;margin:16px auto 0;font-size:15px;line-height:1.6;color:#64748b;}
.glass-card {background:#ffffff;border:1px solid #e2e8f0;border-radius:16px;padding:22px;box-shadow:0 4px 18px rgba(15,23,42,.06);margin-bottom:18px;}
label,.stMarkdown label {color:#334155!important;font-weight:600!important;font-size:13px!important;}
.stTextInput input,.stSelectbox>div>div,.stFileUploader section,.stNumberInput input,.stTextArea textarea {background:#ffffff!important;border:1px solid #cbd5e1!important;border-radius:9px!important;color:#1e293b!important;}
.stTextInput input::placeholder,.stTextArea textarea::placeholder {color:#94a3b8!important;}
.stButton>button,.stDownloadButton>button {width:100%;min-height:44px;border-radius:10px;border:1px solid #2563eb;background:#2563eb;color:#ffffff;font-size:15px;font-weight:700;}
.stButton>button:hover,.stDownloadButton>button:hover {background:#1d4ed8;border-color:#1d4ed8;color:#ffffff;}
.pipeline-card {min-height:115px;padding:15px;border-radius:14px;background:#ffffff;border:1px solid #e2e8f0;box-shadow:0 2px 8px rgba(15,23,42,.04);margin-bottom:10px;}
.pipeline-name {font-family:'Syne',sans-serif;font-size:15px;font-weight:700;margin:6px 0;color:#1e293b;}
.pipeline-state {font-family:'DM Mono',monospace;font-size:11px;letter-spacing:1px;text-transform:uppercase;}
[data-testid="stChatMessage"] {background:#ffffff;border:1px solid #e2e8f0;border-radius:14px;padding:14px;margin-bottom:12px;}
div[data-testid="stExpander"] {background:#ffffff;border:1px solid #e2e8f0;border-radius:12px;}
[data-testid="stAlert"] {border-radius:10px;}
/* Floating chatbot launcher */
.st-key-chat_launcher {position:fixed!important;right:24px!important;bottom:24px!important;width:64px!important;z-index:999999!important;}
.st-key-chat_launcher button {width:64px!important;height:64px!important;min-height:64px!important;border-radius:50%!important;padding:0!important;font-size:27px!important;background:#2563eb!important;border:1px solid #1d4ed8!important;box-shadow:0 6px 20px rgba(37,99,235,.28)!important;color:#fff!important;}
.st-key-chat_launcher button:hover {background:#1d4ed8!important;transform:translateY(-2px) scale(1.04);}
div[data-testid="stDialog"] > div {background:#ffffff!important;border:1px solid #dbe3ef!important;border-radius:16px!important;}
div[data-testid="stDialog"] [data-testid="stVerticalBlock"] {color:#1f2937;}
</style>
"""

HERO_HTML = """
<div class="hero">
  <div class="hero-eyebrow">Python · LangChain · Hugging Face · FAISS · Ollama</div>
  <h1>Document Q&amp;A <span>RAG Assistant</span></h1>
  <p class="hero-sub">Your knowledge base is loaded and ready. Ask questions in the chat interface or upload new documents anytime to update your vectors.</p>
</div>
"""

PIPELINE_META = (
    ("Knowledge base", "Find or load your saved database"),
    ("Chunk preparation", "Reuse existing chunks or split source files"),
    ("FAISS vectors", "Create or load the searchable index"),
    ("Chat assistant", "Retrieve context and generate answers"),
)
PIPELINE_SYMBOLS = {"idle": "○", "running": "◌", "complete": "✓", "cached": "📁", "error": "!"}
PIPELINE_COLORS = {"idle": "#a1a1aa", "running": "#fbbf24", "complete": "#34d399", "cached": "#0ea5e9", "error": "#fb7185"}
STEP_ICONS = {"idle": "○", "running": "◌", "done": "✓", "error": "!"}


def render_header() -> None:
    """Inject custom styles and render the hero banner."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(HERO_HTML, unsafe_allow_html=True)


def render_pipeline_cards(placeholder, states: list[str]) -> None:
    """Render the 4-card pipeline status bar inside a placeholder."""
    with placeholder.container():
        cols = st.columns(4)
        for col, (name, desc), state in zip(cols, PIPELINE_META, states):
            color = PIPELINE_COLORS.get(state, PIPELINE_COLORS["idle"])
            symbol = PIPELINE_SYMBOLS.get(state, "○")
            with col:
                st.markdown(
                    f'<div class="pipeline-card">'
                    f'<div style="font-size:22px;color:{color}">{symbol}</div>'
                    f'<div class="pipeline-name">{name}</div>'
                    f'<div class="pipeline-state" style="color:{color}">{state}</div>'
                    f'<div style="font-size:12px;color:#71717a;margin-top:8px">{desc}</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )


def render_db_banner(is_ready: bool, db_loaded_notice: bool, chunk_count: int, source_count: int, load_error: str | None) -> None:
    """Render the database status notice below the pipeline cards."""
    if db_loaded_notice and is_ready:
        st.success(
            f"📁 **Existing FAISS database loaded from disk!** Loaded {chunk_count} indexed chunks across "
            f"{source_count} source(s). Open the chat with the floating 💬 button or upload new files below."
        )
    elif load_error:
        st.warning(f"⚠️ Saved FAISS database found but failed to load: {load_error}. Upload documents below to rebuild.")
    elif not is_ready:
        st.info("ℹ️ **No vector database found.** Upload PDF or TXT documents below and click **Build / Replace Knowledge Base**.")


def render_upload_section(active_model: str):
    """Render the Upload & Update Knowledge Base card and return user inputs."""
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("### 📄 Upload & Update Knowledge Base")
    st.caption("Uploaded PDF/TXT files are saved to `documents/` and chunked. If none are uploaded, existing chunks or `documents/` files are used.")
    uploaded_files = st.file_uploader("Upload PDF or TXT files", type=["pdf", "txt"], accept_multiple_files=True)

    col1, col2 = st.columns(2)
    with col1:
        model_name = st.text_input("Ollama model", value=active_model, help="Must be installed locally with Ollama.")
    with col2:
        top_k = st.selectbox("Retrieved chunks (Top-K)", [2, 3, 4, 5, 6], index=2)

    process_button = st.button("⚡ Build / Replace Knowledge Base", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
    return uploaded_files, model_name, top_k, process_button


def render_source_documents(source_docs: list) -> None:
    """Render retrieved source chunks in an expander."""
    if not source_docs:
        return
    with st.expander(f"📚 Retrieved source chunks ({len(source_docs)})"):
        for n, doc in enumerate(source_docs, start=1):
            source = doc.metadata.get("source", "Unknown source")
            page = doc.metadata.get("page")
            page_label = f" · Page {page + 1}" if isinstance(page, int) else ""
            st.markdown(f"**{n}. {source}{page_label}**")
            st.write(doc.page_content)
            if n < len(source_docs):
                st.divider()


def render_step_dropdown(steps: list[dict], expanded: bool = False) -> None:
    """Render step-by-step RAG execution inside a dropdown expander."""
    if not steps:
        return
    with st.expander(f"🧭 Execution steps ({len(steps)})", expanded=expanded):
        for step in steps:
            icon = STEP_ICONS.get(step.get("state"), "•")
            st.markdown(f"{icon} **{step['title']}** — {step['detail']}")


def render_chat_dialog_ui(
    is_ready: bool,
    chunk_count: int,
    source_count: int,
    active_model: str,
    chat_history: list[dict],
    is_pending: bool,
    on_submit: Callable[[], None],
    on_clear: Callable[[], None],
    on_close: Callable[[], None],
) -> None:
    """Render the chat dialog contents (header, message list, input bar)."""
    if not is_ready:
        st.warning("⚠️ Knowledge base not ready. Please upload documents and build the database first.")
        if st.button("Close"):
            on_close()
        return

    st.caption(f"📊 {chunk_count} chunks · 📁 {source_count} source(s) · 🤖 Model: {active_model}")

    with st.container(height=390, border=True):
        if not chat_history:
            st.markdown("👋 **Hello!** Ask a question about your documents.")

        for item in chat_history:
            with st.chat_message("user"):
                st.markdown(item["question"])
            with st.chat_message("assistant"):
                if item.get("status") == "pending":
                    st.markdown("⏳ *Preparing your answer...*")
                    render_step_dropdown(item.get("steps", []), expanded=True)
                else:
                    st.markdown(item.get("answer", ""))
                    render_step_dropdown(item.get("steps", []), expanded=False)
                    render_source_documents(item.get("sources", []))

    st.session_state.setdefault("dialog_input", "")
    st.text_input(
        "Message",
        placeholder="Ask a question about your documents...",
        label_visibility="collapsed",
        key="dialog_input",
        on_change=on_submit,
        disabled=is_pending,
    )

    send_col, clear_col = st.columns([3, 1])
    with send_col:
        st.button("Send ➤", use_container_width=True, on_click=on_submit, disabled=is_pending)
    with clear_col:
        st.button("Clear", use_container_width=True, on_click=on_clear)


def format_chat_markdown(chat_history: list[dict]) -> str:
    """Format conversation history as a downloadable Markdown string."""
    lines = ["# Document Q&A Conversation\n"]
    for item in chat_history:
        lines.append(f"## User\n{item['question']}\n\n## Assistant\n{item['answer']}\n")
        if item.get("sources"):
            lines.append("## Retrieved sources")
            for doc in item["sources"]:
                src = doc.metadata.get("source", "Unknown source")
                lines.append(f"- {src}: {doc.page_content[:500]}")
        lines.append("\n---\n")
    return "\n".join(lines)


def render_download_button(chat_history: list[dict]) -> None:
    """Render the conversation Markdown download button when history exists."""
    if not chat_history:
        return
    st.download_button(
        "📥 Download conversation (.md)",
        format_chat_markdown(chat_history),
        "document_qa_conversation.md",
        "text/markdown",
        use_container_width=True,
    )

PACKAGE_DETAILS = [
    (
        "streamlit",
        "Interactive Web UI",
        "Renders the dashboard, file uploader, pipeline status cards, and floating chat dialog.",
    ),
    (
        "langchain-core",
        "LCEL & Document Primitives",
        "Provides Document objects, prompts, runnables, and output parsers for RAG orchestration.",
    ),
    (
        "langchain-community",
        "Document Loaders & Integrations",
        "Supplies PyPDFLoader and TextLoader to read PDF and TXT files from documents/.",
    ),
    (
        "langchain-text-splitters",
        "Recursive Chunking",
        "Splits documents via RecursiveCharacterTextSplitter into overlapping chunks for retrieval.",
    ),
    (
        "faiss-cpu / sentence-transformers",
        "Embeddings & Vector Index",
        "Generates embeddings and stores/searches vectors locally in FAISS/current.",
    ),
    (
        "ollama / langchain-ollama",
        "Local LLM Inference",
        "Runs your selected local Ollama model to answer questions from retrieved chunks.",
    ),
]


def render_package_details() -> None:
    """Render an expandable card listing key packages and their roles in the RAG pipeline."""
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    with st.expander("📦 Important Packages & Pipeline Roles", expanded=False):
        st.caption("Core libraries powering ingestion, chunking, vector indexing, local LLM generation, and the UI.")
        for pkg_name, role, description in PACKAGE_DETAILS:
            st.markdown(f"**`{pkg_name}` — {role}:** {description}")
    st.markdown("</div>", unsafe_allow_html=True)