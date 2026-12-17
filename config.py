"""All project settings in one place."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")

# ---------- Data locations ----------
PDF_DIR = ROOT / "data" / "pdfs"                         # one PDF per World Cup (from Wikipedia)
SHEET_CSV = ROOT / "data" / "sheet" / "world_cup_results.csv"  # table to upload to Google Sheets
INDEX_DIR = ROOT / "index"                               # saved FAISS vector database
EVAL_DIR = ROOT / "eval"
CHATS_DIR = ROOT / "chats"                               # saved chats (chat history in the app)

# Public Google Sheet link (Share -> "Anyone with the link" -> Viewer).
# If empty, the local CSV above is used instead.
GOOGLE_SHEET_URL = os.getenv("GOOGLE_SHEET_URL", "").strip()

# ---------- Scraping ----------
# Every men's World Cup (none were held in 1942 and 1946).
WORLD_CUP_YEARS = [y for y in range(1930, 2027, 4) if y not in (1942, 1946)]
USER_AGENT = "WorldCupAssistant-StudentProject/1.0 (educational RAG demo)"

# ---------- Embeddings & vector store ----------
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"   # free HuggingFace model, runs locally on CPU
CHUNK_SIZE = 800                             # characters per chunk
CHUNK_OVERLAP = 120
TOP_K = 8                                    # chunks retrieved per question

# ---------- LLM (Groq, free) ----------
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
# Each agent can use its own model. On Groq's free tier every model has its own daily limit
# (about 100 requests a day each), so spreading the agents over 3 models triples what you can ask.
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()          # Stats, Research, Guide
ROUTER_MODEL = os.getenv("ROUTER_MODEL", "openai/gpt-oss-20b").strip()       # Router (small + fast)
REVIEWER_MODEL = os.getenv("REVIEWER_MODEL", "qwen/qwen3.8-27b").strip()     # Reviewer (fact-checker)

# ---------- Agents ----------
# The Reviewer agent fact-checks every answer (one extra, fast LLM call). "false" turns it off.
USE_REVIEWER = os.getenv("USE_REVIEWER", "true").strip().lower() == "true"

# ---------- Memory ----------
# "buffer"  = keep the full chat history
# "summary" = keep the last few messages + an LLM summary of older ones
MEMORY_TYPE = os.getenv("MEMORY_TYPE", "buffer").strip()
SUMMARY_KEEP_LAST = 6   # messages kept word-for-word in summary mode
