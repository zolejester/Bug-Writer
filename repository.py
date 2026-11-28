
import os
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://host.docker.internal:11434"
)

CHROMA_DIR = "./chroma_local_db"

embeddings = OllamaEmbeddings(
    model="nomic-embed-text:v1.5",
    base_url=OLLAMA_BASE_URL
)

vector_store = Chroma(
    collection_name="bug_knowledge",
    embedding_function=embeddings,
    persist_directory=CHROMA_DIR
)


def sync_bug_formats(bug_formats: list[dict]) -> None:
    """
    Store bug categories and their templates in Chroma.
    Each item contains category, description and template.
    """

    documents = []
    ids = []

    for bug in bug_formats:
        category = bug["category"]

        # Information used to identify the bug type
        documents.append(
            Document(
                page_content=(
                    f"Bug category: {category}\n"
                    f"Description: {bug['description']}"
                ),
                metadata={
                    "doc_type": "classification",
                    "category": category
                }
            )
        )
        ids.append(f"classification_{category}")

        # Exact format required for writing the bug
        documents.append(
            Document(
                page_content=bug["template"],
                metadata={
                    "doc_type": "template",
                    "category": category
                }
            )
        )
        ids.append(f"template_{category}")

    vector_store.add_documents(
        documents=documents,
        ids=ids
    )


def find_bug_type_context(user_input: str):
    return vector_store.similarity_search(
        user_input,
        k=3,
        filter={"doc_type": "classification"}
    )


def get_bug_template(bug_type: str):
    results = vector_store.similarity_search(
        bug_type,
        k=1,
        filter={
            "$and": [
                {"doc_type": "template"},
                {"category": bug_type}
            ]
        }
    )

    return results[0].page_content if results else None



"""
from langchain_core.documents import Document

doc = Document(
    page_content="Gameplay Issues: Problems with player controls and gameplay mechanics.",
    metadata={"doc_type": "classification", "category": "Gameplay Issues"}
)

vector_store.add_documents([doc], ids=["gameplay_001"])

1. Read each bug section.
2. Convert its contents into a Document.
3. Add the documents to ChromaDB.
"""