import os
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://host.docker.internal:11434")
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_local_db")

# Embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text:v1.5",
    base_url=OLLAMA_BASE_URL,
)

# Instance
vector_store = Chroma(
    collection_name="local_docs",
    embedding_function=embeddings,
    persist_directory=CHROMA_DIR,
)


def upsert_documents(docs: list[Document], ids: list[str]) -> None:
    """Safely inserts or updates documents without creating duplicates."""
    vector_store.add_documents(documents=docs, ids=ids)


def seed_initial_data() -> None:
    """Seeds default bug categories only if the collection is empty."""
    if vector_store._collection.count() > 0:
        return

    initial_docs = [
        Document(
            page_content="Bug Categories: UI issues, Gameplay Issues, Maps and modes issues, AI NPC Behaviour issues, Online errors",
            metadata={"type": "taxonomy"},
        ),
        Document(
            page_content="UI Issues Template: Summary, Steps to Reproduce, Expected UI Behavior, Actual UI Behavior, Resolution/Aspect Ratio.",
            metadata={"type": "template", "category": "UI issues"},
        ),
        Document(
            page_content="Gameplay Issues Template: Summary, Build Version, Reproduction Rate, Steps to Reproduce, Expected Result, Actual Result.",
            metadata={"type": "template", "category": "Gameplay Issues"},
        ),
    ]
    initial_ids = ["taxonomy_main", "tpl_ui", "tpl_gameplay"]
    upsert_documents(initial_docs, initial_ids)


if __name__ == "__main__":
    seed_initial_data()
    print(f"Vector DB initialized. Total records: {vector_store._collection.count()}")