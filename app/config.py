# ============================================================
#  config.py — Central Configuration File
#  ✅ Step 1: Add your FREE Groq API key as a Streamlit Secret
#  Get it at: https://console.groq.com (no credit card needed)
# ============================================================

import os
import streamlit as st

# 🔑 Your FREE Groq API Key
# For local development: set GROQ_API_KEY environment variable
# For Streamlit Cloud: add GROQ_API_KEY in Settings -> Secrets
try:
    GROQ_API_KEY = st.secrets.get("GROQ_API_KEY", os.getenv("GROQ_API_KEY", ""))
except:
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  LLM Settings
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# Best free model on Groq for accuracy
GROQ_MODEL = "llama3-70b-8192"

# Max tokens for the AI answer (keep short = faster + cheaper)
MAX_TOKENS = 512

# Temperature: 0.0 = very factual, 1.0 = creative
TEMPERATURE = 0.1

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PDF & Chunking Settings
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# Characters per chunk when splitting PDF text
CHUNK_SIZE = 800

# Overlap between chunks so context isn't lost at boundaries
CHUNK_OVERLAP = 100

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Vector Search Settings
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# How many top-matching chunks to retrieve for each question
TOP_K_RESULTS = 4

# Embedding model (free, runs locally — no API needed)
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  App Settings
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

APP_TITLE = "PDF QA AI Agent"
APP_ICON  = "📄"
MAX_PDF_SIZE_MB = 20
