"""STEP 8 - Evaluation metrics (K = 3).

Hit Rate @3       : 1 if a chunk from the correct page is in the top 3, else 0
MRR               : mean of 1 / rank of the first chunk from the correct page
Answer Correctness: share of the reference answer's key facts found in the answer
Faithfulness      : share of answer sentences supported by the retrieved context
                    (a sentence is supported if >= 70% of its words are in the context)
Refusal Rate      : share of out-of-document questions that were correctly refused
"""
import csv
import re

from rag.retrieve import tokenize


def load_golden(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["should_refuse"] = r["should_refuse"].strip().lower() == "yes"
        r["relevant_page"] = int(r["relevant_page"]) if r["relevant_page"] else None
        r["key_facts"] = [k.strip() for k in r["key_facts"].split(";") if k.strip()]
    return rows


def _norm(s):
    return " ".join(re.sub(r"[^a-z0-9>]+", " ", s.lower()).split())


def hit_and_rr(retrieved_pages, relevant_page):
    for rank, p in enumerate(retrieved_pages, start=1):
        if p == relevant_page:
            return 1, 1.0 / rank
    return 0, 0.0


def correctness(answer, key_facts):
    if not key_facts:
        return 0.0
    a = _norm(answer)
    return sum(_norm(k) in a for k in key_facts) / len(key_facts)


def faithfulness(answer, context):
    body = re.sub(r"\[page\s*\d+\]", "", answer, flags=re.I)
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", body) if tokenize(s)]
    if not sentences:
        return 1.0
    ctx = set(tokenize(context))
    supported = 0
    for s in sentences:
        toks = tokenize(s)
        if sum(t in ctx for t in toks) / len(toks) >= 0.7:
            supported += 1
    return supported / len(sentences)


def score_question(q, retrieved, result):
    """Returns one row for results.csv."""
    pages = [c["page"] for c in retrieved]
    context = " ".join(c["text"] for c in retrieved)
    row = {"id": q["id"], "question": q["question"], "should_refuse": q["should_refuse"],
           "retrieved_ids": " ".join(c["id"] for c in retrieved),
           "retrieved_pages": " ".join(map(str, pages)),
           "answer": result["answer"], "refused": result["refused"]}
    if q["should_refuse"]:
        row.update(hit=None, rr=None, correctness=None, faithfulness=None)
    else:
        hit, rr = hit_and_rr(pages, q["relevant_page"])
        row.update(hit=hit, rr=rr,
                   correctness=0.0 if result["refused"] else correctness(result["answer"], q["key_facts"]),
                   faithfulness=None if result["refused"] else faithfulness(result["answer"], context))
    return row


def summarise(rows):
    inscope = [r for r in rows if not r["should_refuse"]]
    outscope = [r for r in rows if r["should_refuse"]]
    answered = [r for r in inscope if r["faithfulness"] is not None]
    avg = lambda xs: sum(xs) / len(xs) if xs else 0.0
    return {
        "hit": avg([r["hit"] for r in inscope]),
        "mrr": avg([r["rr"] for r in inscope]),
        "correctness": avg([r["correctness"] for r in inscope]),
        "faithfulness": avg([r["faithfulness"] for r in answered]),
        "refused_ok": sum(r["refused"] for r in outscope),
        "n_out": len(outscope),
        "refusal_rate": avg([1.0 if r["refused"] else 0.0 for r in outscope]),
        "wrong_refusals": sum(r["refused"] for r in inscope),
    }
