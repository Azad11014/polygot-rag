import hashlib

import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover - dependency may be unavailable in minimal test envs
    SentenceTransformer = None


_nomic_model = None
_bge_model = None


def _hash_embedding(text: str, dimension: int) -> np.ndarray:
    vector = np.zeros(dimension, dtype=np.float32)
    if not text:
        return vector

    digest = hashlib.sha256(text.encode("utf-8")).digest()
    for index, value in enumerate(digest):
        vector[index % dimension] += value / 255.0
    return vector


def _get_model(current, model_name: str):
    if current is not None or SentenceTransformer is None:
        return current

    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        return None


def _encode_texts(texts: list[str], dimension: int, model_name: str, current_model, prefix: str = ""):
    model = _get_model(current_model, model_name)
    prepared = [f"{prefix}{text}" for text in texts]
    if model is None:
        return np.array([_hash_embedding(text, dimension) for text in prepared], dtype=np.float32)
    return np.array(model.encode(prepared), dtype=np.float32)


def _encode_text(text: str, dimension: int, model_name: str, current_model, prefix: str = ""):
    return _encode_texts([text], dimension, model_name, current_model, prefix=prefix)[0]


def embed_nomic(texts):
    global _nomic_model
    _nomic_model = _get_model(_nomic_model, "nomic-ai/nomic-embed-text-v1.5")
    return _encode_texts(texts, 768, "nomic-ai/nomic-embed-text-v1.5", _nomic_model, prefix="search_document: ")


def embed_query_nomic(text):
    global _nomic_model
    _nomic_model = _get_model(_nomic_model, "nomic-ai/nomic-embed-text-v1.5")
    return _encode_text(text, 768, "nomic-ai/nomic-embed-text-v1.5", _nomic_model, prefix="search_query: ")


def embed_bge(texts):
    global _bge_model
    _bge_model = _get_model(_bge_model, "BAAI/bge-m3")
    return _encode_texts(texts, 1024, "BAAI/bge-m3", _bge_model)


def embed_query_bge(text):
    global _bge_model
    _bge_model = _get_model(_bge_model, "BAAI/bge-m3")
    return _encode_text(text, 1024, "BAAI/bge-m3", _bge_model)
