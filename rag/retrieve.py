"""STEP 6 - Retrieve.

Required pipeline : Hybrid Search = BM25 keyword search + dense (SBERT) search,
                    merged with Reciprocal Rank Fusion, top K = 3 chunks.
Naive baseline    : plain top-3 dense search only.

Both read the SAME chunks from the ChromaDB vector store built in STEP 5.
"""
import re

from rank_bm25 import BM25Okapi

import config
from rag.embed import embed

STOPWORDS = set("""a an the is are was were be been am i my me we our you your it its
this that these those to of in on at for from by with and or but if so do does did can
could should would will how what why when where which who whom there here as not no
any all just about into than then them they he she his her has have had up out""".split())


def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+(?:[.-][a-z0-9]+)*", text.lower())
            if t not in STOPWORDS]


class Retriever:
    def __init__(self, collection):
        self.col = collection
        data = collection.get(include=["documents", "metadatas"])
        self.ids = data["ids"]
        self.docs = dict(zip(data["ids"], data["documents"]))
        self.pages = {i: m["page"] for i, m in zip(data["ids"], data["metadatas"])}
        self.bm25 = BM25Okapi([tokenize(self.docs[i]) for i in self.ids])

    # ---------- the two retrievers ----------
    def dense_search(self, question, n=config.CANDIDATES):
        q_vec = embed([question])[0].tolist()
        res = self.col.query(query_embeddings=[q_vec], n_results=min(n, len(self.ids)))
        ids = res["ids"][0]
        sims = [1 - d for d in res["distances"][0]]           # cosine distance -> similarity
        return list(zip(ids, sims))

    def bm25_search(self, question, n=config.CANDIDATES):
        scores = self.bm25.get_scores(tokenize(question))
        ranked = sorted(zip(self.ids, scores), key=lambda x: x[1], reverse=True)
        return [(i, s) for i, s in ranked[:n] if s > 0]       # no keyword match = not ranked

    # ---------- pipelines ----------
    def _pack(self, rows):
        for r in rows:
            r["text"] = self.docs[r["id"]]
            r["page"] = self.pages[r["id"]]
        return rows

    def naive(self, question, k=config.TOP_K):
        dense = self.dense_search(question)
        rows = [{"id": i, "dense_rank": r, "bm25_rank": None, "score": s, "dense_sim": s}
                for r, (i, s) in enumerate(dense[:k], start=1)]
        return self._pack(rows), (dense[0][1] if dense else 0.0)

    def hybrid(self, question, k=config.TOP_K):
        dense = self.dense_search(question)
        bm25 = self.bm25_search(question)
        dense_rank = {i: r for r, (i, _) in enumerate(dense, start=1)}
        dense_sim = dict(dense)
        bm25_rank = {i: r for r, (i, _) in enumerate(bm25, start=1)}

        # Reciprocal Rank Fusion: score(d) = sum over lists of 1 / (RRF_K + rank)
        rrf = {}
        for ranks in (dense_rank, bm25_rank):
            for i, r in ranks.items():
                rrf[i] = rrf.get(i, 0.0) + 1.0 / (config.RRF_K + r)

        top = sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:k]
        rows = [{"id": i, "dense_rank": dense_rank.get(i), "bm25_rank": bm25_rank.get(i),
                 "score": s, "dense_sim": dense_sim.get(i, 0.0)} for i, s in top]
        return self._pack(rows), (dense[0][1] if dense else 0.0)
