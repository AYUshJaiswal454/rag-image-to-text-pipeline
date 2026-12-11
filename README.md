# RAG Assignment · Image-to-Text Pipeline

A RAG assistant that answers questions about a **scanned document** (text is inside
images, so OCR is required). It uses exactly the required methods:

| Step | What | Method used | File |
|---|---|---|---|
| 1 | Load & Extract | PyMuPDF renders each page at 300 dpi → **Tesseract OCR**, page number kept | `rag/ocr.py` |
| 2 | Clean | Whitespace · Header & Footer · Page Number · Duplicate Text · Text Normalization | `rag/clean.py` |
| 3 | Chunk | **Semantic Chunking** (split where neighbour-sentence SBERT similarity drops; never across pages) | `rag/chunk.py` |
| 4 | Embed | **Sentence Transformers** `all-MiniLM-L6-v2` (384-dim) | `rag/embed.py` |
| 5 | Vector Store | **ChromaDB** (persistent, cosine) | `rag/store.py` |
| 6 | Retrieve | **Hybrid Search**: BM25 + dense, merged with **Reciprocal Rank Fusion**, top K = 3 | `rag/retrieve.py` |
| 7 | Generate | LLM answers **only from context**, **cites the page**, **refuses** if not in document | `rag/generate.py` |
| 8 | Evaluate | Naive RAG (plain top-3 dense) vs Required pipeline: Hit@3, MRR, Correctness, Faithfulness, Refusal Rate | `rag/evaluate.py` |

## The document

`data/novalink_router_manual_scanned.pdf` is a 5-page user manual for a fictional
Wi-Fi router (made by `make_scanned_pdf.py`). Every page is **only an image** (no
text layer), with a running header, a running footer, a "Page N of 5" line, slight
tilt and paper noise like a real scan. One safety note is repeated on two pages to
test duplicate removal. Questions are written the way a real user describes a
problem ("my internet stops at the same time every night").

## Setup (macOS)

```bash
brew install tesseract                 # OCR engine
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                   # then add your GEMINI_API_KEY (optional)
```

LLM choice (automatic). Used for the submitted results: Ollama `llama3.2` (`ollama pull llama3.2`).
1. `GEMINI_API_KEY` in `.env` → Gemini (`gemini-2.5-flash`)
2. else, if Ollama is running → Ollama (`OLLAMA_MODEL`, default `llama3.2`)
3. else → no LLM: the best matching sentences from the retrieved chunks are returned (still cited and still refused when out of scope)

## Run

```bash
python main.py                                        # fresh start: steps 0-8
python main.py --question "instructor's question"     # demo + 1 instructor question
python main.py --ask                                  # then type questions live
```

Every run **deletes `chroma_db/` and rebuilds the index** (fresh start), prints one
block per step as in the Terminal Output Guide, and writes:
- `terminal_output.txt` – everything printed on screen
- `results.csv` – one row per golden question per pipeline

The 3 demo questions are in `config.py` (`DEMO_QUESTIONS`); the last one is out of scope and must be refused.

## Refusal ("refuse if not in the document")

Two layers:
1. **Similarity gate (added step):** if the best chunk's cosine similarity to the question is below `REFUSAL_THRESHOLD` (0.35), the system refuses without calling the LLM.
2. **LLM instruction:** the prompt tells the LLM to reply exactly *"I couldn't find this in the document."* when the context does not contain the answer.

## Evaluation (`golden_test_set.csv`)

12 in-scope questions (reference answer, key facts, correct page) + 4 out-of-scope questions that must be refused.

| Metric | How it is computed |
|---|---|
| Hit Rate @3 | 1 if any of the top-3 chunks comes from the correct page |
| MRR | mean of 1 / rank of the first chunk from the correct page |
| Answer Correctness | share of the reference answer's key facts present in the answer |
| Faithfulness | share of answer sentences whose words are ≥70% found in the retrieved context |
| Refusal Rate | share of out-of-scope questions correctly refused (in-scope wrong refusals are reported separately) |

**Naive RAG** = plain top-3 dense search over the same ChromaDB chunks.
**Required** = hybrid BM25 + dense with RRF. Both use the same generator, so the
difference comes only from retrieval.

## Results

Run on macOS (Apple Silicon), Python 3.12.16, Tesseract 5.5.5, LLM = Ollama `llama3.2`.
Full per-question rows are in `results.csv`; the full log is `terminal_output.txt`.

| Pipeline | Hit@3 | MRR | Answer Correctness | Faithfulness | Refusal Rate |
|---|---|---|---|---|---|
| A. Naive RAG (top-3 dense) | 1.00 | 1.00 | 0.76 | 0.92 | 1.00 (4 of 4) |
| B. Required (Hybrid BM25 + dense, RRF) | 1.00 | 0.96 | 0.76 | 0.92 | 1.00 (4 of 4) |

Wrongly refused in-scope questions: 0 for both pipelines.

**What the numbers show**
- **Retrieval is solved for this document.** Both pipelines put the correct page in the top 3 for all 12 questions. The manual is short (14 chunks), so dense search alone is already strong.
- **Hybrid vs naive.** The two pipelines tie on every metric except MRR. On Q11 ("stop my kid using the internet late at night") BM25 keyword matches pulled a page-3 chunk up to rank 1, pushing the correct page-4 chunk to rank 2 (RR 0.5). BM25 helps most when the user types exact terms from the manual (e.g. "RESET", "WAN", "1800"); on a bigger document with many similar sections the hybrid advantage would be larger.
- **Refusal works in two layers.** The VPN demo question had a similarity of 0.42 (above the 0.35 gate) and was still refused by the LLM, because the context did not contain the answer. All 4 out-of-scope questions were refused, and no in-scope question was refused.
- **Prompt change improved faithfulness from 0.65 to 0.92.** In the first run llama3.2 added facts that are not in the manual (e.g. "around 20-25 devices", "9 PM to 7 AM"). Adding "do not add advice, numbers or times that are not in the context" to the prompt removed these.
- **Remaining error (Q6).** For a far-away bedroom the LLM recommends the 5 GHz band, although the retrieved page says the 2.4 GHz band has the longer range. The right chunk was retrieved (page 2, rank 1) — this is a reasoning error of the small 3B LLM, not a retrieval error. A larger model (e.g. Gemini) should fix it.
- **Correctness is strict.** It checks the exact key facts; a correct answer that leaves out one fact (e.g. Q5 omits the 192.168.0.1 address) scores 0.5.

## Project structure

```
├── main.py                 # runs steps 0-8, writes terminal_output.txt + results.csv
├── config.py               # all settings
├── make_scanned_pdf.py     # creates the scanned input PDF
├── golden_test_set.csv
├── data/novalink_router_manual_scanned.pdf
├── rag/ ocr.py clean.py chunk.py embed.py store.py retrieve.py generate.py evaluate.py
├── results.csv             # produced by main.py
└── terminal_output.txt     # produced by main.py
```
