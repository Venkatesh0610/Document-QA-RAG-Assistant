"""RAG retrieval and response generation using Ollama."""

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda  
# Wraps a normal Python function as a LangChain Runnable so it can be used in LCEL pipelines with the | operator.

DEFAULT_MODEL = "llama3.2:latest"


# Prompt template
PROMPT = ChatPromptTemplate.from_template("""
You are an official HR assistant for ACME Technologies.

Answer the question using ONLY the provided context.

Rules:
- Do not use outside knowledge.
- Do not make up information.
- If the answer is not in the context, say:
  "I cannot find this information in the employee policy."
- Keep your answer clear and concise.

Context:
{context}

Question:
{question}

Answer:
""")


# Convert retrieved documents into context
def format_documents(documents):
    context = ""

    for doc in documents:
        source = doc.metadata.get("source", "Unknown")
        context += f"\nSource: {source}\n{doc.page_content}\n"

    return context



def _extract_question(x) -> str:
    return x["question"] if isinstance(x, dict) else str(x)


def build_rag_chain(vector_store, model_name=DEFAULT_MODEL, temperature=0.1, top_k=4):
    retriever = vector_store.as_retriever(
        search_kwargs={"k": top_k}
    )

    llm = ChatOllama(
        model=model_name,
        temperature=temperature,
    )

    question_getter = RunnableLambda(_extract_question)

    chain = (
        {
            "context": question_getter | retriever | format_documents,
            "question": question_getter,
        }
        | PROMPT
        | llm
        | StrOutputParser()
    )

    return chain, retriever