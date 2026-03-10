# ============================================================
#  pdf_loader.py — PDF Upload & Text Extraction
#  Uses PyMuPDF (fitz) to extract clean text from PDF files
# ============================================================

import fitz  # PyMuPDF
import os


def load_pdf(uploaded_file) -> dict:
    """
    Extract all text from a Streamlit uploaded PDF file.

    Args:
        uploaded_file: Streamlit UploadedFile object

    Returns:
        dict with keys:
            - text     (str)  : full extracted text
            - pages    (int)  : total page count
            - words    (int)  : approximate word count
            - filename (str)  : original file name
            - success  (bool) : whether extraction succeeded
            - error    (str)  : error message if failed
    """

    # ── Validate file ────────────────────────────────────────
    if uploaded_file is None:
        return _error("No file provided.")

    # Check file size (in bytes)
    file_bytes = uploaded_file.read()
    size_mb = len(file_bytes) / (1024 * 1024)

    from app.config import MAX_PDF_SIZE_MB
    if size_mb > MAX_PDF_SIZE_MB:
        return _error(f"File too large ({size_mb:.1f} MB). Max allowed: {MAX_PDF_SIZE_MB} MB.")

    # ── Extract text using PyMuPDF ───────────────────────────
    try:
        # Open PDF from bytes (no need to save to disk)
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        full_text = ""
        page_count = len(doc)  # Store page count BEFORE closing

        for page_num in range(page_count):
            page = doc[page_num]
            page_text = page.get_text("text")  # Extract plain text
            full_text += page_text + "\n\n"    # Add spacing between pages

        doc.close()

        # Clean up whitespace
        clean_text = " ".join(full_text.split())

        # Validate extracted text
        if len(clean_text) < 50:
            return _error(
                "Could not extract readable text from this PDF. "
                "It may be a scanned/image-based PDF. "
                "Please use a text-based PDF."
            )

        word_count = len(clean_text.split())

        return {
            "text": clean_text,
            "pages": page_count,
            "words": word_count,
            "filename": uploaded_file.name,
            "success": True,
            "error": None,
        }

    except Exception as e:
        return _error(f"Failed to read PDF: {str(e)}")


def _error(message: str) -> dict:
    """Helper to return a consistent error dict."""
    return {
        "text": "",
        "pages": 0,
        "words": 0,
        "filename": "",
        "success": False,
        "error": message,
    }
