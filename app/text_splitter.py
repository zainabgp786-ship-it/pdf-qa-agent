# ============================================================
#  text_splitter.py — Split PDF Text into Smaller Chunks
#
#  Why split? Because:
#  1. LLMs have token limits — can't send entire PDF
#  2. Smaller chunks = more precise search results
#  3. Overlap ensures context isn't lost at chunk boundaries
# ============================================================

from app.config import CHUNK_SIZE, CHUNK_OVERLAP


def split_text(text: str) -> list[str]:
    """
    Split a long text into overlapping chunks.

    Args:
        text (str): Full extracted PDF text

    Returns:
        list[str]: List of text chunks

    Example:
        If CHUNK_SIZE=800 and CHUNK_OVERLAP=100:
        - Chunk 1: characters 0    → 800
        - Chunk 2: characters 700  → 1500  (100-char overlap)
        - Chunk 3: characters 1400 → 2200  (100-char overlap)
        - ...and so on
    """

    if not text or len(text.strip()) == 0:
        return []

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        # Define end of this chunk
        end = start + CHUNK_SIZE

        # Extract chunk
        chunk = text[start:end].strip()

        # Only add non-empty chunks
        if chunk:
            chunks.append(chunk)

        # Move forward — subtract overlap so chunks share context
        start += CHUNK_SIZE - CHUNK_OVERLAP

        # Safety: stop if we've gone past the text
        if start >= text_length:
            break

    return chunks


def get_chunk_stats(chunks: list[str]) -> dict:
    """
    Return basic stats about the chunks (for display in UI).

    Returns:
        dict with total_chunks, avg_size, min_size, max_size
    """
    if not chunks:
        return {"total_chunks": 0, "avg_size": 0, "min_size": 0, "max_size": 0}

    sizes = [len(c) for c in chunks]

    return {
        "total_chunks": len(chunks),
        "avg_size": int(sum(sizes) / len(sizes)),
        "min_size": min(sizes),
        "max_size": max(sizes),
    }
