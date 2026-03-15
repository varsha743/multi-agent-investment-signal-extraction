import os

OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "phi3:mini")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

CHROMA_PERSIST_DIR = os.environ.get("CHROMA_PERSIST_DIR", "./chroma_db")

TOP_K_PASSAGES = int(os.environ.get("TOP_K_PASSAGES", "5"))
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "200"))

EARNINGS_DATASET = "lamini/earnings-calls-qa"
EDGAR_DATASET = "gtfintechlab/ipo-text"

MAX_DOCS_PER_DATASET = int(os.environ.get("MAX_DOCS_PER_DATASET", "500"))
