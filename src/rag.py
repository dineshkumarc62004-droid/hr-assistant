"""RAG over the Employee Handbook: Load & Split, Store, Retrieve, Expose."""

import time

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DATA_DIR,
    EMBEDDING_MODEL,
    GOOGLE_API_KEY,
    HANDBOOK_PATH,
    RETRIEVER_K,
)

# Gemini free tier: 100 embedding requests per minute.
# We embed in batches below that limit and pause between them.
BATCH_SIZE = 80
PAUSE_SECONDS = 62
MAX_RETRIES = 5

# The embedded handbook is saved here, so embedding happens only once.
# Delete this file if you change the PDF, chunk settings or embedding model.
INDEX_PATH = DATA_DIR / "handbook_index.json"


# STEP 1 — Load & Split
def load_and_split() -> list[Document]:
    loader = PyPDFLoader(str(HANDBOOK_PATH))
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return splitter.split_documents(documents)


def _add_with_retry(vector_store: InMemoryVectorStore, batch: list[Document]) -> None:
    """Add one batch; if the rate limit is hit, wait and try again."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            vector_store.add_documents(batch)
            return
        except Exception as exc:
            rate_limited = "RESOURCE_EXHAUSTED" in str(exc) or "429" in str(exc)
            if not rate_limited or attempt == MAX_RETRIES:
                raise
            print(f"Rate limit hit, waiting {PAUSE_SECONDS}s (retry {attempt}/{MAX_RETRIES})...")
            time.sleep(PAUSE_SECONDS)


# STEP 2 — Store
def build_vector_store() -> InMemoryVectorStore:
    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GOOGLE_API_KEY,
    )

    # Reuse the saved index if we already embedded the handbook.
    if INDEX_PATH.exists():
        return InMemoryVectorStore.load(str(INDEX_PATH), embeddings)

    chunks = load_and_split()
    vector_store = InMemoryVectorStore(embeddings)
    total = len(chunks)
    print(f"Embedding {total} handbook chunks (first run only, this can take a few minutes)...")

    for start in range(0, total, BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        _add_with_retry(vector_store, batch)
        print(f"  embedded {min(start + BATCH_SIZE, total)}/{total}")
        if start + BATCH_SIZE < total:
            time.sleep(PAUSE_SECONDS)

    vector_store.dump(str(INDEX_PATH))
    return vector_store


# STEP 3 — Retrieve
def build_retriever():
    vector_store = build_vector_store()
    return vector_store.as_retriever(search_kwargs={"k": RETRIEVER_K})


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


# STEP 4 — Expose retrieval to the agent as a tool (LangChain v1)
def build_handbook_tool(retriever):
    """Wrap the retriever in a tool the agent can choose to call.

    The docstring of the inner function is what the model reads when it decides
    whether to use it, so it describes the ROUTE 1 case from the system prompt.
    """

    @tool("search_handbook")
    def search_handbook(query: str) -> str:
        """Search the PROITBRIDGE Employee Handbook and return the relevant text.

        Use this for GENERAL policy or knowledge questions -- questions that ask
        what a rule IS, e.g. "What is the casual leave policy?", "What is the
        standard probation period?", "What is the remote work allowance policy?".

        Do NOT use this to calculate a value or to check whether one specific
        request is allowed -- use the matching HR tool for that.

        query: the employee's policy question, in plain English.
        """
        documents = retriever.invoke(query)
        context = format_docs(documents)
        return context or "No relevant section was found in the Employee Handbook."

    return search_handbook
