# 📄 PDF QA AI Agent — Streamlit

A professional AI-powered PDF Question Answering Agent built with Python + Streamlit.
Uses **Groq's free API** (LLaMA 3.3 70B) + **FAISS** vector search — costs **$0**.

---

## 🚀 Setup Guide (Step by Step)

### Step 1 — Get Your FREE Groq API Key
1. Go to 👉 https://console.groq.com
2. Sign up with Google or GitHub *(no credit card required)*
3. Click **API Keys → Create API Key**
4. Copy your key

### Step 2 — Add Your API Key
Open `app/config.py` and replace:
```python
GROQ_API_KEY = "your_groq_api_key_here"
```
With your actual key:
```python
GROQ_API_KEY = "gsk_xxxxxxxxxxxxxxxxxxxxxxxx"
```

### Step 3 — Create Virtual Environment (Recommended)
```bash
# Create venv
python -m venv venv

# Activate on Windows
venv\Scripts\activate

# Activate on Mac/Linux
source venv/bin/activate
```

### Step 4 — Install Dependencies
```bash
pip install -r requirements.txt
```
> ⏳ First install may take 2–3 minutes (downloads embedding model ~80MB)

### Step 5 — Run the App
```bash
streamlit run run.py
```
Then open your browser at: **http://localhost:8501**

---

## 📁 Folder Structure

```
pdf_qa_agent/
│
├── app/
│   ├── __init__.py       ← Makes 'app' a Python package
│   ├── main.py           ← Streamlit UI (main interface)
│   ├── pdf_loader.py     ← PDF text extraction (PyMuPDF)
│   ├── text_splitter.py  ← Split text into chunks
│   ├── embeddings.py     ← Convert text to vectors (MiniLM)
│   ├── vector_store.py   ← FAISS vector database
│   ├── qa_engine.py      ← Groq API + answer generation
│   └── config.py         ← API key & all settings
│
├── data/                 ← (Optional) Store sample PDFs here
├── models/               ← (Auto) Cached embedding model
├── venv/                 ← Virtual environment
├── requirements.txt      ← Python dependencies
├── run.py                ← App entry point
└── README.md             ← This file
```

---

## 🧠 How the AI Pipeline Works

```
PDF Upload
    ↓
Extract Text (PyMuPDF)
    ↓
Split into Chunks (800 chars with 100-char overlap)
    ↓
Convert Chunks → Embeddings (MiniLM-L6-v2, runs locally)
    ↓
Store in FAISS Vector Database
    ↓
User asks a Question
    ↓
Convert Question → Embedding
    ↓
Search FAISS for Top 4 Similar Chunks
    ↓
Send Chunks + Question → Groq LLM (LLaMA 3.3 70B)
    ↓
---

## 🌟 Features

- **Free AI**: Powered by Groq's LLaMA 3.3 70B model (no API costs)
- **Local Embeddings**: Sentence transformers run offline (no data sent to cloud)
- **Fast Search**: FAISS vector database for instant similarity search
- **PDF Support**: Handles text-based PDFs up to 20MB
- **Streamlit UI**: Clean, professional web interface
- **Secure**: API keys stored locally, not in code

---

## 📋 Requirements

- Python 3.8+
- Internet connection (for Groq API calls)
- 2GB+ RAM (for embedding model)

---

## 🚀 Deployment (Optional)

### Streamlit Cloud
1. Push your code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Set main file path: `run.py`
5. Add secrets:
   ```
   GROQ_API_KEY = "your_key_here"
   GROQ_MODEL = "llama3-70b-8192"
   MAX_TOKENS = "512"
   TEMPERATURE = "0.1"
   ```
6. Deploy!

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Commit changes: `git commit -m 'Add feature'`
4. Push: `git push origin feature-name`
5. Open a Pull Request

---

## 📄 License

MIT License - feel free to use and modify!

---

## 🐛 Troubleshooting

**"API key missing" error?**
- Check `app/config.py` has your Groq key
- For deployment, ensure secrets are set in Streamlit Cloud

**PDF upload fails?**
- Ensure PDF is text-based (not scanned images)
- Check file size < 20MB

**Slow first run?**
- Embedding model downloads ~80MB on first use

---

*Built with ❤️ using Streamlit, FAISS, and Groq*

---

## ⚙️ Configuration (app/config.py)

| Setting              | Default                 | Description                         |
|----------------------|-------------------------|-------------------------------------|
| `GROQ_API_KEY`       | (your key)              | Free Groq API key                   |
| `GROQ_MODEL`         | llama-3.3-70b-versatile | Best free model for accuracy        |
| `TEMPERATURE`        | 0.1                     | Low = factual answers               |
| `CHUNK_SIZE`         | 800                     | Characters per chunk                |
| `CHUNK_OVERLAP`      | 100                     | Overlap between chunks              |
| `TOP_K_RESULTS`      | 4                       | Chunks sent to LLM per question     |
| `EMBEDDING_MODEL`    | all-MiniLM-L6-v2        | Local embedding model (free)        |

---

## 💰 Cost Breakdown

| Component           | Cost  |
|---------------------|-------|
| Groq API (LLaMA 70B)| FREE  |
| FAISS vector search | FREE  |
| SentenceTransformers| FREE  |
| PyMuPDF             | FREE  |
| Streamlit           | FREE  |
| **Total**           | **$0**|

---

## 🔒 Privacy Note
Your PDF text is sent to Groq's API for answer generation.
Do not upload confidential documents you wouldn't want processed by a third-party server.

---

## ❓ Troubleshooting

**"API key missing" error**
→ Open `app/config.py` and paste your Groq key

**"Could not extract text" error**
→ Your PDF is likely scanned/image-based. Use a text-based PDF.

**Slow first run**
→ The embedding model (~80MB) is downloading. Only happens once.

**ModuleNotFoundError**
→ Make sure your virtual environment is activated and you ran `pip install -r requirements.txt`
