"""
main.py - runs the whole assignment from a fresh start and prints one output
block per step (STEP 0 .. STEP 8), exactly as in the Terminal Output Guide.
Everything printed is also saved to terminal_output.txt.

Usage:
    python main.py                       # full run (index + demo + evaluation)
    python main.py --question "..."      # also ask the instructor's question
    python main.py --ask                 # after the run, type questions live
"""
import argparse
import csv
import sys
import time
import warnings
from datetime import datetime
from importlib.metadata import version

warnings.filterwarnings("ignore")

import config
from rag.chunk import semantic_chunks
from rag.clean import clean_pages
from rag.embed import embed
from rag.evaluate import load_golden, score_question, summarise
from rag.generate import answer, pick_provider, provider_label
from rag.ocr import load_and_extract, tesseract_version
from rag.retrieve import Retriever
from rag.store import build_store, reset_store


class Tee:
    """Print to the screen AND save to terminal_output.txt."""
    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.file.write(s)

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def header(title):
    print(f"\n\n========== {title} ==========")


def fmt(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def lib(name):
    try:
        return f"{name}=={version(name)}"
    except Exception:
        return f"{name}==?"


# ------------------------------------------------------------------ steps
def step0(provider):
    header("STEP 0: RUN INFO")
    print(f"Student / team : {config.STUDENT}")
    print(f"Document       : {config.PDF_PATH.split('/')[-1]}")
    print(f"Python version : {sys.version.split()[0]}")
    print("Libraries      : " + ", ".join(lib(n) for n in
          ["pymupdf", "pytesseract", "sentence-transformers", "chromadb", "rank-bm25"]))
    print(f"OCR engine     : Tesseract {tesseract_version()}")
    print(f"LLM used       : {provider_label(provider)}")
    print(f"Run started    : {datetime.now():%Y-%m-%d %H:%M:%S}")


def step1():
    header("STEP 1: LOAD & EXTRACT (IMAGE TO TEXT)")
    pages = load_and_extract()
    print(f"File: {config.PDF_PATH.split('/')[-1]}")
    print(f"Pages loaded: {len(pages)}")
    print("Page | Text layer chars | Images | OCR chars | Method")
    for p in pages:
        print(f"{p['page']:<4} | {p['text_layer_chars']:<16} | {p['images']:<6} | "
              f"{p['ocr_chars']:<9} | {p['method']}")
    print(f"Total characters: {sum(p['ocr_chars'] for p in pages)}")
    return pages


def step2(pages):
    header("STEP 2: CLEAN")
    cleaned, counts = clean_pages(pages)
    before = sum(len(p["text"]) for p in pages)
    after = sum(len(p["text"]) for p in cleaned)
    print(f"Characters before cleaning: {before}")
    print(f"Characters after cleaning : {after}")
    print(f"{'Method':<27} | Count")
    for m, c in counts.items():
        print(f"{m:<27} | {c}")
    print("--- Sample BEFORE (page 1, first 300 characters) ---")
    print(pages[0]["text"][:300])
    print("--- Sample AFTER (page 1, first 300 characters) ---")
    print(cleaned[0]["text"][:300])
    return cleaned


def step3(cleaned):
    header("STEP 3: CHUNK (SEMANTIC)")
    chunks = semantic_chunks(cleaned)
    lens = [len(c["text"]) for c in chunks]
    print("Method: Semantic Chunking (split where similarity between neighbouring sentences drops)")
    print(f"Parameters: model={config.EMBED_MODEL.split('/')[-1]}, similarity_threshold="
          f"{config.SIM_THRESHOLD}, min_chars={config.MIN_CHARS}, max_chars={config.MAX_CHARS}, "
          "never across pages")
    print(f"Number of chunks: {len(chunks)}")
    print(f"Chunk length (characters): min {min(lens)} | avg {sum(lens) // len(lens)} | max {max(lens)}")
    for i, c in enumerate(chunks[:2], start=1):
        print(f"--- Sample chunk {i} ---")
        print(f"id: {c['id']} | metadata: page {c['page']}")
        print(c["text"])
    return chunks


def step4(chunks):
    header("STEP 4: EMBED")
    t = time.time()
    vectors = embed([c["text"] for c in chunks])
    took = time.time() - t
    print(f"Model: {config.EMBED_MODEL} (SBERT)")
    print(f"Embedding dimension: {vectors.shape[1]}")
    print(f"Vectors created: {len(vectors)}")
    print(f"Time taken: {took:.2f} s")
    return vectors


def step5(chunks, vectors):
    header("STEP 5: VECTOR STORE")
    col = build_store(chunks, vectors)
    print("Store: ChromaDB")
    print(f"Collection / index name: {config.COLLECTION}")
    print(f"Vectors stored: {col.count()}")
    print(f"Distance metric: {col.metadata.get('hnsw:space', 'cosine')}")
    return col


def step6(retriever, questions):
    header("STEP 6: RETRIEVE (HYBRID SEARCH)")
    out = []
    for n, q in enumerate(questions):
        chunks, top_sim = retriever.hybrid(q)
        if n:
            print("----------")
        print(f"Question: {q}")
        print("Rank | Chunk id | Page | Dense rank | BM25 rank | RRF score")
        for r, c in enumerate(chunks, start=1):
            print(f"{r:<4} | {c['id']:<8} | {c['page']:<4} | {str(c['dense_rank'] or '-'):<10} | "
                  f"{str(c['bm25_rank'] or '-'):<9} | {c['score']:.4f}")
        out.append((q, chunks, top_sim))
    return out


def step7(retrieved, provider, labels):
    header("STEP 7: ANSWERS")
    for n, ((q, chunks, top_sim), label) in enumerate(zip(retrieved, labels), start=1):
        res = answer(q, chunks, top_sim, provider)
        print(f"Q{n}{label}: {q}")
        print(f"A{n}: {res['answer']}")
        print(f"Sources: {', '.join(c['id'] for c in chunks)}")
        print(f"Refused: {'YES' if res['refused'] else 'NO'} "
              f"(top score {top_sim:.2f}, threshold {config.REFUSAL_THRESHOLD})")
        print("----------")


def run_pipeline(name, retrieve_fn, golden, provider):
    rows, t = [], time.time()
    for q in golden:
        chunks, top_sim = retrieve_fn(q["question"])
        res = answer(q["question"], chunks, top_sim, provider)
        row = score_question(q, chunks, res)
        row["pipeline"] = name
        rows.append(row)
    return rows, (time.time() - t) / len(golden)


def print_pipeline_table(name, rows):
    print(f"Pipeline: {name}")
    print("ID  | Hit@3 | RR   | Correctness | Faithfulness | Refused")
    for r in rows:
        hit = "-" if r["hit"] is None else str(r["hit"])
        print(f"{r['id']:<3} | {hit:<5} | {fmt(r['rr']):<4} | {fmt(r['correctness']):<11} | "
              f"{fmt(r['faithfulness']):<12} | {'yes' if r['refused'] else 'no'}")
    print()


def step8(retriever, provider):
    header("STEP 8: EVALUATION (K = 3)")
    golden = load_golden(config.GOLDEN_SET)
    naive_rows, naive_t = run_pipeline("Naive RAG", retriever.naive, golden, provider)
    hyb_rows, hyb_t = run_pipeline("Required (Hybrid)", retriever.hybrid, golden, provider)
    print_pipeline_table("Naive RAG", naive_rows)
    print_pipeline_table("Required (Hybrid)", hyb_rows)

    print("---------- SUMMARY ----------")
    print("Pipeline           | Hit@3 | MRR  | Correctness | Faithfulness | Refusal rate")
    sums = {}
    for name, rows in (("Naive RAG", naive_rows), ("Required (Hybrid)", hyb_rows)):
        s = summarise(rows)
        sums[name] = s
        print(f"{name:<18} | {s['hit']:.2f}  | {s['mrr']:.2f} | {s['correctness']:.2f}        | "
              f"{s['faithfulness']:.2f}         | {s['refusal_rate']:.2f} "
              f"({s['refused_ok']} of {s['n_out']})")
    print(f"Wrongly refused in-scope questions: Naive {sums['Naive RAG']['wrong_refusals']} | "
          f"Required {sums['Required (Hybrid)']['wrong_refusals']}")
    print(f"Average time per question: Naive {naive_t:.2f} s | Required {hyb_t:.2f} s")

    fields = ["pipeline", "id", "question", "should_refuse", "retrieved_ids", "retrieved_pages",
              "hit", "rr", "correctness", "faithfulness", "refused", "answer"]
    with open(config.RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in naive_rows + hyb_rows:
            w.writerow({k: ("" if r[k] is None else (round(r[k], 3) if isinstance(r[k], float) else r[k]))
                        for k in fields})
    print(f"Saved per-question results to {config.RESULTS_CSV}")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--question", help="instructor's question, shown in STEP 6 and STEP 7")
    ap.add_argument("--ask", action="store_true", help="type extra questions after the run")
    args = ap.parse_args()

    sys.stdout = Tee(config.TERMINAL_LOG)
    start = time.time()
    provider = pick_provider()

    reset_store()                                  # fresh start every run
    step0(provider)
    pages = step1()
    cleaned = step2(pages)
    chunks = step3(cleaned)
    vectors = step4(chunks)
    col = step5(chunks, vectors)

    retriever = Retriever(col)
    questions = list(config.DEMO_QUESTIONS)
    labels = ["", "", " (out of scope)"]
    if args.question:
        questions.append(args.question)
        labels.append(" (instructor)")
    retrieved = step6(retriever, questions)
    step7(retrieved, provider, labels)
    step8(retriever, provider)

    header(f"RUN COMPLETE: {time.time() - start:.1f} s")

    if args.ask:
        print("\nAsk your own question (press Enter on an empty line to quit).")
        while True:
            q = input("\nQuestion: ").strip()
            if not q:
                break
            chunks, top_sim = retriever.hybrid(q)
            res = answer(q, chunks, top_sim, provider)
            print(f"Answer : {res['answer']}")
            print(f"Sources: {', '.join(c['id'] for c in chunks)}")


if __name__ == "__main__":
    main()
