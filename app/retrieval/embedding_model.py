from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Load the embedding model once.
model = SentenceTransformer(MODEL_NAME)


def generate_embeddings(chunks: list[dict]):
    """
    Convert text chunks into numerical embeddings.

    Returns a NumPy array containing one embedding per chunk.
    """

    if not chunks:
        raise ValueError("No text chunks provided.")

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return embeddings


def generate_query_embedding(query: str):
    """
    Convert a user's question into an embedding.
    """

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    embedding = model.encode(
        query,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return embedding