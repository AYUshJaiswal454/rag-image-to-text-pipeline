"""STEP 5 - Vector Store: ChromaDB (persistent, cosine distance)."""
import shutil

import chromadb

import config


def reset_store():
    """Fresh start: delete the saved database folder."""
    shutil.rmtree(config.CHROMA_DIR, ignore_errors=True)


def build_store(chunks, vectors):
    client = chromadb.PersistentClient(path=config.CHROMA_DIR)
    try:
        client.delete_collection(config.COLLECTION)
    except Exception:
        pass
    col = client.create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"})
    col.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=[v.tolist() for v in vectors],
        metadatas=[{"page": c["page"]} for c in chunks],
    )
    return col


def get_store():
    client = chromadb.PersistentClient(path=config.CHROMA_DIR)
    return client.get_collection(config.COLLECTION)
