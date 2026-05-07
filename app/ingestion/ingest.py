from pathlib import Path

from app.utils.chunking import chunk_text
from app.utils.language import detect_language_type
from app.services.embedding_service import embed_nomic, embed_bge

def ingest_documents(docs, store):
    for doc in docs:
        chunks = chunk_text(doc)
        lang = detect_language_type(doc)

        if lang == "english":
            embeddings = embed_nomic(chunks)
            store.add(embeddings, chunks, "nomic")
        else:
            embeddings = embed_bge(chunks)
            store.add(embeddings, chunks, "bge")


def load_documents_from_text_file(file_path: str | Path) -> list[str]:
    path = Path(file_path)
    if not path.exists():
        return []

    content = path.read_text(encoding="utf-8").strip()
    if not content:
        return []

    return [doc.strip() for doc in content.split("\n\n") if doc.strip()]
