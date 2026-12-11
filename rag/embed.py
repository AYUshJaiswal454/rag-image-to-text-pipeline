"""STEP 4 - Embed with Sentence Transformers (SBERT): all-MiniLM-L6-v2 (384-dim)."""
from functools import lru_cache

import config


@lru_cache(maxsize=1)
def get_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBED_MODEL)


def embed(texts):
    """List of strings -> numpy array (n, 384). Vectors are L2-normalised,
    so a dot product between two vectors IS their cosine similarity."""
    return get_model().encode(list(texts), normalize_embeddings=True,
                              show_progress_bar=False)
