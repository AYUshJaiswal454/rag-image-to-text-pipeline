"""STEP 3 - Semantic Chunking.

Idea: a document changes topic between some sentences. If two neighbouring
sentences are about the same thing their SBERT embeddings are similar; where
the similarity DROPS below a threshold we start a new chunk.

Rules:
  * split where cosine(sentence_i, sentence_i+1) < SIM_THRESHOLD
  * a chunk never grows beyond MAX_CHARS
  * chunks shorter than MIN_CHARS are merged into their neighbour
  * chunks NEVER cross pages, so every chunk has exactly one page number
"""
import re

import numpy as np

import config
from rag.embed import embed

# split after . ! ? followed by space + capital/digit, but NOT after "2." (numbered headings)
SENT_RE = re.compile(r"(?<!\b\d\.)(?<=[.!?])\s+(?=[A-Z0-9\"'])")


def _is_heading(para):
    return len(para) < 70 and not para.rstrip().endswith((".", "?", "!", ":"))


def split_sentences(text):
    """Paragraphs -> sentences. A heading (short line without a full stop) is
    glued to the first sentence after it, so the topic name stays in the chunk."""
    sentences, pending_heading = [], ""
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        if _is_heading(para):
            pending_heading = (pending_heading + " " + para).strip()
            continue
        parts = [s.strip() for s in SENT_RE.split(para) if s.strip()]
        if pending_heading and parts:
            parts[0] = f"{pending_heading}: {parts[0]}"
            pending_heading = ""
        sentences.extend(parts)
    if pending_heading:
        sentences.append(pending_heading)
    return sentences


def _merge_small(chunks):
    merged = []
    for c in chunks:
        if merged and (len(c) < config.MIN_CHARS or len(merged[-1]) < config.MIN_CHARS) \
                and len(merged[-1]) + len(c) + 1 <= config.MAX_CHARS:
            merged[-1] = merged[-1] + " " + c
        else:
            merged.append(c)
    return merged


def semantic_chunks(cleaned_pages):
    """Returns list of dicts: {id, page, text}."""
    all_chunks = []
    for page in cleaned_pages:
        sents = split_sentences(page["text"])
        if not sents:
            continue
        vecs = embed(sents)
        sims = [float(np.dot(vecs[i], vecs[i + 1])) for i in range(len(sents) - 1)]

        chunks, cur = [], sents[0]
        for i, sim in enumerate(sims):
            nxt = sents[i + 1]
            too_big = len(cur) + 1 + len(nxt) > config.MAX_CHARS
            if sim < config.SIM_THRESHOLD or too_big:
                chunks.append(cur)
                cur = nxt
            else:
                cur = cur + " " + nxt
        chunks.append(cur)

        for j, text in enumerate(_merge_small(chunks)):
            all_chunks.append({"id": f"p{page['page']}_c{j:02d}",
                               "page": page["page"], "text": text})
    return all_chunks
