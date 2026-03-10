# ============================================================
#  main.py — Streamlit UI for PDF QA AI Agent
#  Run with: streamlit run run.py
# ============================================================

import streamlit as st
import sys
import os

# ── Path fix so 'app' imports work correctly ─────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config      import APP_TITLE, APP_ICON, GROQ_API_KEY
from app.pdf_loader  import load_pdf
from app.text_splitter import split_text, get_chunk_stats
from app.embeddings  import embed_chunks, embed_query
from app.vector_store import VectorStore
from app.qa_engine   import answer_question

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Page Config
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="centered",
    initial_sidebar_state="expanded",
)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Custom CSS Styling
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

st.markdown("""
<style>
/* ── Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Main background ── */
.stApp { background-color: #0f1117; }

/* ── Header ── */
.main-header {
    text-align: center;
    padding: 2rem 0 1rem 0;
}
.main-header h1 {
    font-size: 2.2rem;
    font-weight: 700;
    color: #ffffff;
    margin-bottom: 0.3rem;
}
.main-header p {
    color: #8b8fa8;
    font-size: 1rem;
}

/* ── Cards ── */
.card {
    background: #1a1d2e;
    border: 1px solid #2a2d3e;
    border-radius: 12px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
}

/* ── Answer box ── */
.answer-box {
    background: #0d1f12;
    border: 1px solid #1a4a25;
    border-left: 4px solid #22c55e;
    border-radius: 10px;
    padding: 1.2rem 1.4rem;
    color: #dcfce7;
    font-size: 1rem;
    line-height: 1.7;
    white-space: pre-wrap;
}

/* ── Not found box ── */
.notfound-box {
    background: #1f1205;
    border: 1px solid #4a2a0a;
    border-left: 4px solid #f59e0b;
    border-radius: 10px;
    padding: 1.2rem 1.4rem;
    color: #fef3c7;
    font-size: 1rem;
}

/* ── Error box ── */
.error-box {
    background: #1f0d0d;
    border: 1px solid #4a1a1a;
    border-left: 4px solid #ef4444;
    border-radius: 10px;
    padding: 1.2rem 1.4rem;
    color: #fee2e2;
    font-size: 0.95rem;
    white-space: pre-wrap;
}

/* ── PDF info strip ── */
.pdf-info {
    background: #131929;
    border: 1px solid #1e3a5f;
    border-left: 4px solid #3b82f6;
    border-radius: 10px;
    padding: 0.9rem 1.2rem;
    color: #bfdbfe;
    font-size: 0.9rem;
}

/* ── Stats row ── */
.stat-item {
    text-align: center;
    background: #1a1d2e;
    border: 1px solid #2a2d3e;
    border-radius: 8px;
    padding: 0.8rem;
}
.stat-value { font-size: 1.4rem; font-weight: 700; color: #60a5fa; }
.stat-label { font-size: 0.75rem; color: #6b7280; margin-top: 2px; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: #13151f;
    border-right: 1px solid #1f2235;
}

/* ── Button ── */
.stButton > button {
    background: linear-gradient(135deg, #3b82f6, #6366f1);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.6rem 1.5rem;
    font-weight: 600;
    font-size: 1rem;
    width: 100%;
    transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.88; }

/* ── Input ── */
.stTextArea textarea {
    background: #1a1d2e !important;
    border: 1px solid #2a2d3e !important;
    color: #e8e8f0 !important;
    border-radius: 8px !important;
}
.stTextArea textarea:focus {
    border-color: #3b82f6 !important;
    box-shadow: 0 0 0 2px rgba(59,130,246,0.2) !important;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background: #1a1d2e;
    border: 1.5px dashed #2a2d3e;
    border-radius: 10px;
    padding: 0.5rem;
}

/* ── Divider ── */
hr { border-color: #1f2235; }

/* ── Chunk expanders ── */
.streamlit-expanderHeader {
    background: #1a1d2e !important;
    border: 1px solid #2a2d3e !important;
    border-radius: 8px !important;
}
</style>
""", unsafe_allow_html=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Session State Init
#  (Streamlit re-runs on every interaction — session_state
#   keeps data alive between re-runs)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if "vector_store" not in st.session_state:
    st.session_state.vector_store = VectorStore()

if "pdf_loaded" not in st.session_state:
    st.session_state.pdf_loaded = False

if "pdf_info" not in st.session_state:
    st.session_state.pdf_info = {}

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "qa_history" not in st.session_state:
    st.session_state.qa_history = []   # list of {question, answer}

if "current_file" not in st.session_state:
    st.session_state.current_file = None

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Sidebar
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.markdown("---")

    # API Key check
    if GROQ_API_KEY == "your_groq_api_key_here":
        st.error("⚠️ API key not set!\n\nOpen `app/config.py` and paste your Groq API key.")
        st.markdown("[Get Free Key →](https://console.groq.com)", unsafe_allow_html=False)
    else:
        st.success("✅ Groq API key found")

    st.markdown("---")
    st.markdown("### 📖 How to Use")
    st.markdown("""
1. Upload your PDF
2. Wait for processing
3. Type your question
4. Click **Get Answer**
""")

    st.markdown("---")
    st.markdown("### 🤖 Model Info")
    st.markdown("""
- **LLM:** LLaMA 3.3 70B
- **Provider:** Groq (Free)
- **Embeddings:** MiniLM-L6-v2
- **Vector DB:** FAISS
""")

    st.markdown("---")

    # Clear history button
    if st.button("🗑️ Clear Q&A History"):
        st.session_state.qa_history = []
        st.rerun()

    # Reset PDF button
    if st.button("🔄 Reset PDF"):
        st.session_state.vector_store.reset()
        st.session_state.pdf_loaded = False
        st.session_state.pdf_info = {}
        st.session_state.chunks = []
        st.session_state.qa_history = []
        st.session_state.current_file = None
        st.rerun()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Main Header
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

st.markdown("""
<div class="main-header">
    <h1>📄 PDF QA AI Agent</h1>
    <p>Upload a PDF · Ask questions · Get precise answers</p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Section 1: PDF Upload & Processing
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

st.markdown("### 📂 Step 1 — Upload Your PDF")

uploaded_file = st.file_uploader(
    label="Choose a PDF file",
    type=["pdf"],
    help="Text-based PDFs work best. Max 20MB.",
    label_visibility="collapsed",
)

# ── Process PDF when a new file is uploaded ──────────────────
if uploaded_file is not None:
    # Detect if this is a NEW file (avoid reprocessing on re-run)
    is_new_file = (st.session_state.current_file != uploaded_file.name)

    if is_new_file:
        st.session_state.pdf_loaded = False
        st.session_state.vector_store.reset()
        st.session_state.qa_history = []
        st.session_state.current_file = uploaded_file.name

    if not st.session_state.pdf_loaded:
        # ── Pipeline: Extract → Split → Embed → Index ──────
        progress = st.progress(0, text="Starting pipeline...")

        # Step 1: Extract text
        progress.progress(10, text="📖 Extracting text from PDF...")
        pdf_result = load_pdf(uploaded_file)

        if not pdf_result["success"]:
            st.markdown(
                f'<div class="error-box">❌ {pdf_result["error"]}</div>',
                unsafe_allow_html=True,
            )
            progress.empty()
            st.stop()

        # Step 2: Split into chunks
        progress.progress(30, text="✂️ Splitting text into chunks...")
        chunks = split_text(pdf_result["text"])
        chunk_stats = get_chunk_stats(chunks)

        if not chunks:
            st.markdown(
                '<div class="error-box">❌ Could not split the PDF text. The document may be empty.</div>',
                unsafe_allow_html=True,
            )
            progress.empty()
            st.stop()

        # Step 3: Generate embeddings
        progress.progress(55, text="🧠 Generating embeddings (first time may take 30s)...")
        embeddings = embed_chunks(chunks)

        # Step 4: Build vector store
        progress.progress(80, text="🗄️ Building vector database...")
        try:
            st.session_state.vector_store.build(chunks, embeddings)
        except Exception as e:
            st.markdown(
                f'<div class="error-box">❌ Failed to build vector store: {str(e)}</div>',
                unsafe_allow_html=True,
            )
            progress.empty()
            st.stop()

        # ── Save results to session ─────────────────────────
        st.session_state.pdf_info = {
            "filename": pdf_result["filename"],
            "pages": pdf_result["pages"],
            "words": pdf_result["words"],
            "chunks": chunk_stats["total_chunks"],
        }
        st.session_state.chunks = chunks
        st.session_state.pdf_loaded = True

        progress.progress(100, text="✅ Done!")
        progress.empty()

# ── Show PDF info if loaded ──────────────────────────────────
if st.session_state.pdf_loaded:
    info = st.session_state.pdf_info

    st.markdown(
        f'<div class="pdf-info">✅ <strong>{info["filename"]}</strong> — '
        f'{info["pages"]} pages · ~{info["words"]:,} words · '
        f'{info["chunks"]} chunks indexed</div>',
        unsafe_allow_html=True,
    )
    st.markdown("")

    # Stats row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f'<div class="stat-item"><div class="stat-value">{info["pages"]}</div><div class="stat-label">Pages</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="stat-item"><div class="stat-value">{info["words"]:,}</div><div class="stat-label">Words</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="stat-item"><div class="stat-value">{info["chunks"]}</div><div class="stat-label">Chunks</div></div>', unsafe_allow_html=True)
    with col4:
        st.markdown(f'<div class="stat-item"><div class="stat-value">✅</div><div class="stat-label">Ready</div></div>', unsafe_allow_html=True)

    st.markdown("---")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #  Section 2: Ask a Question
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    st.markdown("### 💬 Step 2 — Ask a Question")

    question = st.text_area(
        label="Your question",
        placeholder="e.g. What is the main topic of this document?\n     Who is the author?\n     What are the key conclusions?",
        height=110,
        label_visibility="collapsed",
    )

    get_answer_btn = st.button("🔍 Get Answer", use_container_width=True)

    if get_answer_btn:
        if not question.strip():
            st.warning("⚠️ Please type a question first.")
        else:
            with st.spinner("🔍 Searching document and generating answer..."):

                # Step A: Embed the question
                query_vec = embed_query(question.strip())

                # Step B: Search vector store for relevant chunks
                relevant_chunks = st.session_state.vector_store.search(query_vec)

                # Step C: Send to Groq LLM for answer
                result = answer_question(question.strip(), relevant_chunks)

            # ── Display answer ──────────────────────────────
            st.markdown("### 💡 Answer")

            if not result["success"]:
                st.markdown(
                    f'<div class="error-box">{result["error"]}</div>',
                    unsafe_allow_html=True,
                )
            elif result["answer"].strip().lower().startswith("not found"):
                st.markdown(
                    f'<div class="notfound-box">🔍 <strong>Not found in document</strong><br><br>'
                    f'The document does not contain information to answer this question.</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="answer-box">{result["answer"]}</div>',
                    unsafe_allow_html=True,
                )

            # ── Save to history ─────────────────────────────
            if result["success"]:
                st.session_state.qa_history.append({
                    "question": question.strip(),
                    "answer": result["answer"],
                    "chunks_used": len(relevant_chunks),
                })

            # ── Show matched chunks (expandable) ───────────
            if relevant_chunks:
                with st.expander(f"📎 View {len(relevant_chunks)} matched chunks"):
                    for i, item in enumerate(relevant_chunks, 1):
                        score_pct = int(item["score"] * 100)
                        st.markdown(f"**Chunk {i}** — Relevance: `{score_pct}%`")
                        st.text(item["chunk"][:400] + ("..." if len(item["chunk"]) > 400 else ""))
                        st.markdown("---")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #  Section 3: Q&A History
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    if st.session_state.qa_history:
        st.markdown("---")
        st.markdown("### 🕑 Q&A History")

        # Show most recent first
        for i, qa in enumerate(reversed(st.session_state.qa_history)):
            idx = len(st.session_state.qa_history) - i
            with st.expander(f"Q{idx}: {qa['question'][:70]}{'...' if len(qa['question']) > 70 else ''}"):
                st.markdown(f"**Question:** {qa['question']}")
                st.markdown("**Answer:**")
                if qa['answer'].lower().startswith("not found"):
                    st.markdown(f'<div class="notfound-box">{qa["answer"]}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="answer-box">{qa["answer"]}</div>', unsafe_allow_html=True)
                st.caption(f"Used {qa['chunks_used']} chunks from the document")

else:
    # ── Placeholder when no PDF is uploaded ─────────────────
    st.markdown("""
<div style="text-align:center; padding: 3rem 1rem; color: #4b5563;">
    <div style="font-size: 3.5rem; margin-bottom: 1rem;">📄</div>
    <div style="font-size: 1.1rem; color: #6b7280;">Upload a PDF above to get started</div>
    <div style="font-size: 0.85rem; color: #4b5563; margin-top: 0.5rem;">
        Supports text-based PDFs · Max 20MB
    </div>
</div>
""", unsafe_allow_html=True)

# ── Footer ───────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    '<div style="text-align:center; color: #374151; font-size: 0.8rem;">'
    'PDF QA AI Agent · Powered by Groq (Free) · LLaMA 3.3 70B · FAISS · SentenceTransformers'
    '</div>',
    unsafe_allow_html=True,
)
