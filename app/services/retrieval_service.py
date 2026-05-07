from app.services.embedding_service import (
    embed_query_nomic, embed_query_bge
)

def retrieve(query, routes, store, normalized=None):
    results = []

    if "nomic" in routes:
        q = normalized.get("english", query) if normalized else query
        emb = embed_query_nomic(q)
        results += store.search(emb, "nomic")

    if "bge" in routes:
        q = normalized.get("native", query) if normalized else query
        emb = embed_query_bge(q)
        results += store.search(emb, "bge")

    return list(set(results))