"""All settings in one place. Change values here, not inside the code."""
import os

# ---- student info (shown in STEP 0) -------------------------------------
STUDENT = os.getenv("STUDENT", "Ayush Kumar")

# ---- input -------------------------------------------------------------
PDF_PATH = "data/novalink_router_manual_scanned.pdf"
GOLDEN_SET = "golden_test_set.csv"

# ---- step 1: OCR -------------------------------------------------------
OCR_DPI = 300                 # render each page image at 300 dpi before OCR
OCR_LANG = "eng"

# ---- step 2: clean -----------------------------------------------------
HEADER_FOOTER_LINES = 3       # look at first/last N lines of every page
HEADER_FOOTER_MIN_SHARE = 0.6 # a line on >= 60% of pages = header/footer

# ---- step 3: semantic chunking ----------------------------------------
SIM_THRESHOLD = 0.30          # split when neighbour-sentence similarity < this
MIN_CHARS = 120               # merge chunks shorter than this
MAX_CHARS = 700               # never let a chunk grow beyond this

# ---- step 4/5: embeddings + vector store ------------------------------
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHROMA_DIR = "chroma_db"
COLLECTION = "novalink_manual"

# ---- step 6: retrieval -------------------------------------------------
TOP_K = 3                     # final chunks given to the LLM
CANDIDATES = 10               # how many results each retriever returns before RRF
RRF_K = 60                    # standard constant in 1 / (k + rank)

# ---- step 7: generation -----------------------------------------------
# Extra step (allowed): refuse BEFORE calling the LLM if even the best chunk
# is not similar enough to the question.
REFUSAL_THRESHOLD = 0.35
REFUSAL_TEXT = "I couldn't find this in the document."

# LLM choice: "gemini", "ollama" or "none".
#   gemini -> needs GEMINI_API_KEY in your environment / .env
#   ollama -> needs Ollama running locally with OLLAMA_MODEL pulled
#   none   -> no LLM, the best sentences from the top chunk are returned
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

# ---- demo --------------------------------------------------------------
DEMO_QUESTIONS = [
    "My internet stops working at the same time every night. What is wrong?",
    "Can I give my guests Wi-Fi without them seeing my own devices?",
    "How do I set up a VPN server on this router?",          # out of scope
]

# ---- outputs -----------------------------------------------------------
RESULTS_CSV = "results.csv"
TERMINAL_LOG = "terminal_output.txt"
