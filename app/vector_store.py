# ============================================================
#  vector_store.py — Vector Database using FAISS
#
#  What is a vector store?
#  → A database optimized for storing and searching embeddings.
#    Given a query vector, it instantly finds the most similar
#    stored vectors (= most relevant chunks).
#
#  We use FAISS (Facebook AI Similarity Search) — free & fast.
# ============================================================

import numpy as np
import faiss
from app.config import TOP_K_RESULTS


class VectorStore:
    """
    Stores PDF chunk embeddings and finds the most relevant
    chunks for a given question using cosine similarity search.
    """

    def __init__(self):
        self.index = None        # FAISS index (the vector database)
        self.chunks = []         # Original text chunks (parallel to index)
        self.dimension = None    # Embedding size (e.g., 384)
        self.is_built = False    # Whether the store is ready

    def build(self, chunks: list[str], embeddings: np.ndarray):
        """
        Build the vector store from chunks and their embeddings.

        Args:
            chunks     (list[str]) : Text chunks from the PDF
            embeddings (np.ndarray): Embeddings for each chunk
        """
        if len(chunks) == 0 or len(embeddings) == 0:
            raise ValueError("Cannot build vector store: no chunks or embeddings provided.")

        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Mismatch: {len(chunks)} chunks but {len(embeddings)} embeddings."
            )

        self.chunks = chunks
        self.dimension = embeddings.shape[1]

        # ── Create FAISS index ──────────────────────────────
        # IndexFlatIP = Inner Product (works as cosine similarity
        # when embeddings are normalized, which we do in embeddings.py)
        self.index = faiss.IndexFlatIP(self.dimension)

        # Add embeddings to the index
        # FAISS requires float32
        self.index.add(embeddings.astype(np.float32))

        self.is_built = True

    def search(self, query_embedding: np.ndarray, top_k: int = TOP_K_RESULTS) -> list[dict]:
        """
        Find the most relevant chunks for a given query.

        Args:
            query_embedding (np.ndarray): Embedding of the user's question
            top_k           (int)       : Number of top results to return

        Returns:
            list[dict]: Each dict has:
                - chunk (str)  : The relevant text chunk
                - score (float): Similarity score (0.0 to 1.0)
                - index (int)  : Position in original chunk list
        """
        if not self.is_built or self.index is None:
            raise RuntimeError("Vector store not built yet. Please upload and process a PDF first.")

        # Reshape query to 2D array as FAISS expects (1, dim)
        query_vec = query_embedding.reshape(1, -1).astype(np.float32)

        # Limit top_k to available chunks
        k = min(top_k, len(self.chunks))

        # Search — returns (scores, indices) arrays
        scores, indices = self.index.search(query_vec, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:  # FAISS returns -1 for empty slots
                continue
            results.append({
                "chunk": self.chunks[idx],
                "score": float(score),
                "index": int(idx),
            })

        return results

    def reset(self):
        """Clear everything (called when a new PDF is uploaded)."""
        self.index = None
        self.chunks = []
        self.dimension = None
        self.is_built = False

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)
