# Google sheet or doc update triggers API calls to update Vector DB
# This code focus on maintaining the vector DB
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

#embeddings = OllamaEmbeddings(model="nomic-embed-text")
embeddings = OllamaEmbeddings(
    model="nomic-embed-text:v1.5",
    base_url="http://host.docker.internal:11434"
)
# 1. Initialize Chroma locally with disk persistence
vector_store = Chroma(
    collection_name="local_docs",
    embedding_function=embeddings,
    persist_directory="./chroma_local_db"
)

# 2. Add sample documents (only needed once; data persists on disk)
docs = [
    Document(page_content="Different bug types: UI issues, Gameplay Issues, Maps and modes issues, AI NPC Behaviour issues"),
    Document(page_content="Online errors")
]
vector_store.add_documents(docs)