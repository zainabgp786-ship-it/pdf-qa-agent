# ============================================================
#  qa_engine.py — Question Answering Engine (Groq LLM)
#
#  This is the brain of the agent.
#  It takes relevant chunks found by the vector store and
#  sends them to Groq's LLM to generate a clean, short answer.
# ============================================================

import streamlit as st
import requests

# For local development, use config.py; for deployment, use Streamlit secrets
try:
    from app.config import (
        GROQ_API_KEY,
        GROQ_MODEL,
        MAX_TOKENS,
        TEMPERATURE,
    )
except ImportError:
    # Deployment mode: use Streamlit secrets
    GROQ_API_KEY = st.secrets.get("GROQ_API_KEY", "")
    GROQ_MODEL = st.secrets.get("GROQ_MODEL", "llama3-70b-8192")
    MAX_TOKENS = int(st.secrets.get("MAX_TOKENS", 512))
    TEMPERATURE = float(st.secrets.get("TEMPERATURE", 0.1))

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"


def build_prompt(question: str, relevant_chunks: list[dict]) -> str:
    """
    Build the context string from retrieved chunks.

    Args:
        question        (str)       : The user's question
        relevant_chunks (list[dict]): Top matching chunks from vector store

    Returns:
        str: Formatted context text
    """
    context_parts = []
    for i, item in enumerate(relevant_chunks, 1):
        context_parts.append(f"[Chunk {i}]:\n{item['chunk']}")

    context = "\n\n".join(context_parts)
    return context


def build_system_prompt() -> str:
    """Return the system instructions for the LLM."""
    return """You are a precise PDF Question Answering Assistant.

Your rules — follow them strictly:
1. Answer ONLY using the provided document chunks below.
2. Keep your answer SHORT and DIRECT — maximum 3–5 sentences.
3. If the answer cannot be found in the chunks, respond with exactly: "Not found in document"
4. Do NOT make up information or use outside knowledge.
5. Do NOT repeat the question back.
6. Do NOT use filler phrases like "Great question!" or "Certainly!".
7. If a list is needed, use short bullet points (max 5 items).
8. Be factual, clear, and professional."""


def answer_question(question: str, relevant_chunks: list[dict]) -> dict:
    """
    Send the question + relevant chunks to Groq LLM and get an answer.

    Args:
        question        (str)       : User's question
        relevant_chunks (list[dict]): Top matching chunks from vector search

    Returns:
        dict with:
            - answer  (str)  : The generated answer
            - success (bool) : Whether the call succeeded
            - error   (str)  : Error message if failed
    """

    # ── Validate API key ─────────────────────────────────────
    if not GROQ_API_KEY or GROQ_API_KEY == "your_groq_api_key_here":
        return {
            "answer": "",
            "success": False,
            "error": (
                "❌ API key missing!\n\n"
                "Please open app/config.py and paste your free Groq API key.\n"
                "Get yours at: https://console.groq.com"
            ),
        }

    # ── No relevant chunks found ─────────────────────────────
    if not relevant_chunks:
        return {
            "answer": "Not found in document",
            "success": True,
            "error": None,
        }

    # ── Build context and messages ───────────────────────────
    context = build_prompt(question, relevant_chunks)

    user_message = f"""Answer this question using ONLY the document chunks provided.

Question: {question}

Document Chunks:
{context}

Answer (short and direct):"""

    messages = [
        {"role": "system", "content": build_system_prompt()},
        {"role": "user",   "content": user_message},
    ]

    # ── Call Groq API ────────────────────────────────────────
    payload = {
        "model":       GROQ_MODEL,
        "messages":    messages,
        "max_tokens":  MAX_TOKENS,
        "temperature": TEMPERATURE,
    }

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {GROQ_API_KEY}",
    }

    try:
        response = requests.post(
            GROQ_API_URL,
            json=payload,
            headers=headers,
            timeout=30,
        )

        if not response.ok:
            err = response.json().get("error", {})
            return {
                "answer": "",
                "success": False,
                "error": f"Groq API error ({response.status_code}): {err.get('message', 'Unknown error')}",
            }

        data = response.json()
        answer = data["choices"][0]["message"]["content"].strip()

        return {
            "answer": answer,
            "success": True,
            "error": None,
        }

    except requests.exceptions.Timeout:
        return {
            "answer": "",
            "success": False,
            "error": "Request timed out. Please try again.",
        }
    except Exception as e:
        return {
            "answer": "",
            "success": False,
            "error": f"Unexpected error: {str(e)}",
        }
