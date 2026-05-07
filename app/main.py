from pathlib import Path

from fastapi import FastAPI

from app.api.routes import router, store
from app.ingestion.ingest import ingest_documents, load_documents_from_text_file

app = FastAPI()
app.include_router(router)


@app.on_event("startup")
def load_sample_documents() -> None:
    data_file = Path(__file__).resolve().parents[1] / "data" / "sample_docs.txt"
    documents = load_documents_from_text_file(data_file)

    if not documents:
        return

    if store.docs_nomic or store.docs_bge:
        return

    ingest_documents(documents, store)
