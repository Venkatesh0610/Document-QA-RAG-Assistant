# End-to-End RAG Document Q&A Assistant

A Streamlit chat application using LangChain, Hugging Face embeddings, FAISS, and Ollama.

## Features

- **Automatic saved-database detection:** if `FAISS/current/index.faiss` and `FAISS/current/index.pkl` exist, the app loads that trusted local FAISS index on startup and makes chat available immediately.
- **Upload remains available:** upload PDF/TXT files at any time and click **Build / Replace Knowledge Base** to create a new index.
- **Chunk reuse:** if no upload is selected, prepared chunks in `documents/chunks.json`, `documents/chunks.jsonl`, or `documents/chunks.txt` are reused without splitting them again.
- **Source document fallback:** if no prepared chunks exist, source PDF/TXT files in `documents/` are loaded and split.
- **Start/idle pipeline states:** pipeline cards show idle, running, complete, or error status.
- **Chat history:** user questions and assistant answers stay visible during the current Streamlit session.
- Shows retrieved source chunks and lets you download the conversation as Markdown.

## Folder structure

```text
rag-document-assistant/
├── app.py
├── ingestion.py
├── documents/          # Source PDFs/TXT or prepared chunks
├── vector_store.py
├── FAISS/              # Saved index at FAISS/current/
├── rag_chain.py
├── requirements.txt
└── files/              # Optional supporting/output files
```

## Prepared chunks format

Create `documents/chunks.json` as a JSON list. Each item can be a string or object:

```json
[
  {"text": "Employees may work remotely according to the hybrid work policy.", "source": "employee_handbook.pdf", "page": 4},
  {"text": "Manager approval is required for remote work.", "source": "employee_handbook.pdf", "page": 5}
]
```

The code also accepts `page_content`, `chunk`, or `content` instead of `text`. Optional metadata can be supplied in a `metadata` object. For `chunks.jsonl`, put one JSON object per line. `chunks.txt` chunks are separated by a blank line. JSON/JSONL files take priority when found.

## Setup

Python 3.10 or newer is recommended.

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### macOS/Linux

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install Ollama from https://ollama.com/ and pull the default model:

```bash
ollama pull llama3.1:8b
```

Start the application from the project directory:

```bash
streamlit run app.py
```

## Notes

- The embedding model downloads on first use and runs locally on CPU by default.
- If you select uploaded files and click Build / Replace, those uploads take priority over existing chunk files.
- A saved FAISS index is loaded automatically at startup. If you rebuild the knowledge base, it replaces the index under `FAISS/current/`.
- Only load FAISS pickle files from a trusted location. Loading the local index uses Python deserialization for its metadata file.
