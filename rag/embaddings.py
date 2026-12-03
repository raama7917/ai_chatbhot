from sentence_transformers import SentenceTransformer

from config.settings import EMBEDDING_MODEL

model = SentenceTransformer(EMBEDDING_MODEL)

def get_embedding(text: str):

    embedding = model.encode(
        text,
        convert_to_tensor=True,
        show_progress_bar=False
        )

    return embedding.tolist()


def query_embedding(question: str):

    # Placeholder for querying the embedding
    # Implement your logic to query the embedding here
    embedding = model.encode(
        question,
        convert_to_tensor=True,
        show_progress_bar=False
    )

    return embedding.tolist()



