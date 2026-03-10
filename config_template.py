# config_template.py — Copy this to app/config.py and fill in your values

GROQ_API_KEY = "your_groq_api_key_here"  # Get from https://console.groq.com
GROQ_MODEL = "llama3-70b-8192"
MAX_TOKENS = 512
TEMPERATURE = 0.1
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
TOP_K_RESULTS = 4
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
APP_TITLE = "PDF QA AI Agent"
APP_ICON = "📄"
MAX_PDF_SIZE_MB = 20
