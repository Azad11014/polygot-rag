from pathlib import Path

from fastapi import APIRouter, HTTPException

from app.db.vector_store import DualVectorStore
from app.services.llm_service import LLMService
from app.services.normalization_service import normalize_query
from app.services.retrieval_service import retrieve
from app.services.routing_service import route
from app.ingestion.ingest import ingest_documents, load_documents_from_text_file

router = APIRouter()
store = DualVectorStore()
default_llm = LLMService()


@router.post("/query")
def query_api(query: str):
    llm = default_llm
    routes = route(query)

    normalized = None
    if "nomic" in routes and "bge" in routes:
        normalized = normalize_query(query, llm)

    results = retrieve(query, routes, store, normalized)
    answer = llm.answer(query, results)

    return {
        "routes": routes,
        "results": results,
        "answer": answer,
        "llm": {
            "base_url": llm.settings.base_url,
            "model_name": llm.settings.model_name,
        },
    }

@router.post("/re-embed")
def re_embed_api():
    try:
        # Clear existing embeddings
        store.clear()

        # Load documents from sample_docs.txt
        data_file = Path(__file__).resolve().parents[2] / "data" / "sample_docs.txt"
        documents = load_documents_from_text_file(data_file)

        if not documents:
            return {"status": "success", "message": "Store cleared, but no documents found to ingest."}

        # Re-ingest documents
        ingest_documents(documents, store)

        return {
            "status": "success", 
            "message": f"Successfully re-embedded {len(documents)} documents."
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
