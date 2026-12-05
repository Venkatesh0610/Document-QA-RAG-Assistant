
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


DOCUMENTS_DIR = Path("documents")


def load_documents(documents_dir: Path = DOCUMENTS_DIR) -> list[Document]:
    """Load PDF and TXT files from the documents directory."""

    if not documents_dir.exists():
        print(f"Documents directory {documents_dir} does not exist")
        return []

    docs = []

    for path in sorted(documents_dir.glob("*")):

        if not path.is_file():
            continue

        suffix = path.suffix.lower()

        if suffix == ".pdf":
            print(f"Loading PDF: {path}")
            loaded = PyPDFLoader(str(path)).load()

        elif suffix == ".txt":
            print(f"Loading TXT: {path}")
            loaded = TextLoader(
                str(path),
                encoding="utf-8"
            ).load()

        else:
            print(f"Skipping unsupported file: {path}")
            continue

        # Attach source filename to document metadata
        for doc in loaded:
            doc.metadata["source"] = path.name

        docs.extend(loaded)

        print(
            f"Loaded {len(loaded)} page(s)/section(s) "
            f"from {path.name}"
        )

    print(f"Total raw documents loaded: {len(docs)}")

    return docs


def split_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 150
) -> list[Document]:
    """Split documents into overlapping chunks for embedding and retrieval."""

    if not documents:
        print("No documents passed to split_documents")
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )

    chunks = splitter.split_documents(documents)

    print(
        f"Split {len(documents)} document(s) into "
        f"{len(chunks)} chunks "
        f"(size={chunk_size}, overlap={chunk_overlap})"
    )

    return chunks


def get_rag_chunks(
    documents_dir: Path = DOCUMENTS_DIR
) -> list[Document]:
    """Load documents and prepare chunks for RAG ingestion."""

    print(f"Building chunks from {documents_dir}")

    docs = load_documents(documents_dir)

    chunks = split_documents(docs)

    print(f"Returning {len(chunks)} chunks for vector indexing")

    return chunks
