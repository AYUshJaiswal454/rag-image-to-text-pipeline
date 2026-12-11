"""STEP 7 - Generate the answer.

Rules from the assignment:
  * answer ONLY from the retrieved context
  * cite the page it came from
  * refuse if the answer is not in the document

Refusal happens at two levels:
  1. (extra step) similarity gate: if the best chunk's cosine similarity to the
     question is below REFUSAL_THRESHOLD, refuse without calling the LLM.
  2. the LLM itself is told to reply with REFUSAL_TEXT if the context does not
     contain the answer.
"""
import json
import os
import re
import urllib.request

import numpy as np

import config
from rag.chunk import split_sentences
from rag.embed import embed

try:                                  # optional: read GEMINI_API_KEY from .env
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

PROMPT = """You are a support assistant for the NovaLink AX3000 router manual.
Answer the user's question using ONLY the context below.
- Keep the answer short (1-3 sentences) and practical.
- Use only facts written in the context, in the document's own words where possible.
- Do NOT add advice, examples, numbers or times that are not in the context.
- End the answer with the page you used, like [page 3].
- If the context does not contain the answer, reply exactly: {refusal}

Context:
{context}

Question: {question}
Answer:"""


# ---------------------------------------------------------------- providers
def _ollama_models():
    """Names of the models already pulled in Ollama ([] if Ollama is not running)."""
    try:
        with urllib.request.urlopen(config.OLLAMA_URL + "/api/tags", timeout=2) as r:
            return [m["name"] for m in json.loads(r.read()).get("models", [])]
    except Exception:
        return []


def _choose_ollama_model(models):
    """Use OLLAMA_MODEL if it is pulled, otherwise the first chat model available."""
    wanted = config.OLLAMA_MODEL
    for m in models:
        if m == wanted or m.split(":")[0] == wanted.split(":")[0]:
            return m
    chat = [m for m in models if "embed" not in m.lower()]
    return chat[0] if chat else None


def pick_provider():
    p = config.LLM_PROVIDER.lower()
    if p not in ("auto", "ollama"):
        return p
    if p == "auto" and (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        return "gemini"
    model = _choose_ollama_model(_ollama_models())
    if model:
        config.OLLAMA_MODEL = model
        return "ollama"
    return "none"


def provider_label(provider):
    return {"gemini": f"Gemini ({config.GEMINI_MODEL})",
            "ollama": f"Ollama ({config.OLLAMA_MODEL})",
            "none": "none (best passage returned as the answer)"}[provider]


def _call_gemini(prompt):
    from google import genai
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    resp = client.models.generate_content(model=config.GEMINI_MODEL, contents=prompt,
                                          config={"temperature": 0})
    return resp.text.strip()


def _call_ollama(prompt):
    body = json.dumps({"model": config.OLLAMA_MODEL, "prompt": prompt, "stream": False,
                       "options": {"temperature": 0}}).encode()
    req = urllib.request.Request(config.OLLAMA_URL + "/api/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["response"].strip()


def _extractive(question, chunks):
    """No-LLM mode: return the 1-2 sentences from the retrieved chunks that are
    most similar to the question (an exact copy of document text)."""
    best = None
    q = embed([question])[0]
    for c in chunks:
        sents = split_sentences(c["text"])
        sims = embed(sents) @ q
        order = np.argsort(-sims)
        if best is None or sims[order[0]] > best[0]:
            picked = sorted(order[:2])                # keep original order
            best = (float(sims[order[0]]), " ".join(sents[i] for i in picked), c["page"])
    return f"{best[1]} [page {best[2]}]"


# ---------------------------------------------------------------- main entry
def answer(question, chunks, top_sim, provider):
    """Returns dict: {answer, refused, pages_cited}."""
    if not chunks or top_sim < config.REFUSAL_THRESHOLD:
        return {"answer": config.REFUSAL_TEXT, "refused": True, "pages_cited": []}

    if provider == "none":
        text = _extractive(question, chunks)
    else:
        context = "\n\n".join(f"[page {c['page']}] {c['text']}" for c in chunks)
        prompt = PROMPT.format(refusal=config.REFUSAL_TEXT, context=context, question=question)
        try:
            text = _call_gemini(prompt) if provider == "gemini" else _call_ollama(prompt)
        except Exception as e:                       # LLM down -> still answer from the document
            print(f"[LLM error: {e} -> using best passage instead]")
            text = _extractive(question, chunks)

    refused = config.REFUSAL_TEXT.lower().rstrip(".") in text.lower() \
        or "couldn't find" in text.lower() or "could not find" in text.lower()
    if refused:
        return {"answer": config.REFUSAL_TEXT, "refused": True, "pages_cited": []}

    pages = [int(p) for p in re.findall(r"page\s*(\d+)", text, re.I)]
    if not pages:                                      # LLM forgot the citation
        text = f"{text} [page {chunks[0]['page']}]"
        pages = [chunks[0]["page"]]
    return {"answer": text, "refused": False, "pages_cited": pages}
