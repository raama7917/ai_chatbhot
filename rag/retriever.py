from rag.embaddings import get_embedding
from rag.vector_storage import get_collection


def retrieve(query: str, top_k: int = 5):
    collection = get_collection()

    total_docs = collection.count()

    if total_docs == 0:
        return []

    query_embedding = get_embedding(query)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, total_docs),
        include=["documents",
                 "metadatas",
                 "distances"],
    )

    retrived_docs = []

    for i, doc in enumerate(results['documents'][0]):
        retrived_docs.append({
            "text": doc,
            "filename": results['metadatas'][0][i].get("filename", ""),
            "page": results['metadatas'][0][i].get("page", ""),
            "distance": results['distances'][0][i]
        })

    return retrived_docs