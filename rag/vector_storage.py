
import chromadb
import uuid

from config.settings import CROMA_PATH
from rag.embaddings import get_embedding


# Initialize ChromaDB
client = chromadb.PersistentClient(
    path=str(CROMA_PATH)
)


# Create collection
collection = client.get_or_create_collection(
    name="rag_documents",
    metadata={"hnsw:space": "cosine"}
)


def store_documents(chunks, filename):

    if not chunks:
        raise ValueError("No chunks to store.")

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = [get_embedding(text) for text in texts]

    ids = [
        str(uuid.uuid4())
        for _ in chunks
    ]

    metadatas = [
        {
            "filename": filename,
            "page": chunk["page_number"]
        }
        for chunk in chunks
    ]

    # Store in ChromaDB
    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return len(chunks)


def get_collection():

    return collection
