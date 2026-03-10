# ============================================================
#  embeddings.py — Convert Text Chunks into Vector Embeddings
#
#  What is an embedding?
#  → A list of numbers (vector) that represents the meaning
#    of a piece of text. Similar text = similar numbers.
#
#  We use SentenceTransformers (free, runs locally, no API).
#  Model: all-MiniLM-L6-v2 (small, fast, accurate)
# ============================================================

import numpy as np
from sentence_transformers import SentenceTransformer
from app.config import EMBEDDING_MODEL

# ── Load the embedding model (downloaded once, cached locally) ──
# This model is ~80MB and runs on your CPU — completely free
_model = None


def get_model() -> SentenceTransformer:
    """
    Load the embedding model (singleton — loads only once).
    Subsequent calls return the cached model instantly.
    """
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def embed_chunks(chunks: list[str]) -> np.ndarray:
    """
    Convert a list of text chunks into embeddings (vectors).

    Args:
        chunks (list[str]): Text chunks from the PDF

    Returns:
        np.ndarray: 2D array of shape (num_chunks, embedding_dim)
                    e.g. (50 chunks, 384 dimensions)
    """
    if not chunks:
        return np.array([])

    model = get_model()

    # show_progress_bar=False keeps Streamlit output clean
    embeddings = model.encode(
        chunks,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,  # Normalize for cosine similarity
    )

    return embeddings


def embed_query(query: str) -> np.ndarray:
    """
    Convert a single question/query into an embedding.

    Args:
        query (str): The user's question

    Returns:
        np.ndarray: 1D vector of shape (embedding_dim,)
    """
    model = get_model()

    embedding = model.encode(
        query,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    return embedding
