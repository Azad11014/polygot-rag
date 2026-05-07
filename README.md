# Polyglot RAG: Dual-Embedding Architecture

## Overview
Polyglot RAG is a Retrieval-Augmented Generation system designed to seamlessly handle queries across multiple languages, including English, pure native languages (like Bengali and Hindi), and mixed transliterated dialects like "Hinglish" and "Banglish". It achieves this by employing a **Dual-Embedding Strategy**, utilizing different state-of-the-art embedding models tailored for specific language constraints.

## How Multilingual Embedding Works

When a document is ingested, the system analyzes the language using `langdetect`.
- **English Text:** Embedded using `nomic-ai/nomic-embed-text-v1.5`, producing a 768-dimensional vector. These vectors are stored in a dedicated `faiss` index (`index_nomic`).
- **Native/Non-English Text (e.g., Bengali, Hindi):** Embedded using `BAAI/bge-m3`, an advanced multilingual model that maps texts from various languages into a shared vector space, producing a 1024-dimensional vector. These are stored in `index_bge`.

### What does a Bengali vector look like?
If you feed a pure Bengali sentence like `"কীভাবে লগইন করব?"` (How do I log in?) into the `bge-m3` model, it is converted into a dense mathematical representation—an array of **1024 floating-point numbers**. 

It looks conceptually like this in Python:
```python
[
    -0.014523, 
     0.038192, 
    -0.002841, 
    ... (1018 more numbers) ...
     0.041029, 
    -0.019283, 
     0.083110
]
```
These numbers map the semantic meaning of the sentence. Because `bge-m3` is inherently multilingual, the vector for `"কীভাবে লগইন করব?"` will be mathematically very close in the high-dimensional vector space to a Bengali document explaining the login process, and also reasonably close to a Hindi or English sentence with the exact same meaning.

## Query Routing and Translation Pipeline

When a user submits a query, it goes through a dynamic pipeline:

1. **Language Detection (`app/utils/language.py`)**:
   The system categorizes the query as `english`, `native`, or `mixed` (e.g., Hinglish, Banglish). It uses character-set analysis (ASCII checks) and a predefined set of mixed-language markers (e.g., "kaise", "kya", "hai" for Hinglish; "kobe", "kothay", "kivabe" for Banglish).

2. **Routing (`app/services/routing_service.py`)**:
   - `english` -> Routes to `nomic` index only.
   - `native` -> Routes to `bge` index only.
   - `mixed` -> Routes to BOTH `nomic` and `bge` indices.

3. **LLM Translation / Normalization (`app/services/normalization_service.py`)**:
   If a query is routed to *both* indices (i.e., a Hinglish or Banglish query), the LLM translates it into proper English and a proper Native language.
   - **Input:** `"Bhai login kaise karein?"` (Hinglish) or `"Ami kivabe login korbo?"` (Banglish)
   - **LLM Output:** `{"english": "How do I login?", "native": "আমি কীভাবে লগইন করব?"}`
   *Note: If a query is purely native (Bengali), this step is skipped entirely.*

4. **Retrieval (`app/services/retrieval_service.py`)**:
   - **For a Pure Native query (e.g., pure Bengali)**: The raw Bengali text is passed directly to the `bge-m3` model, converted into a 1024-dimensional vector, and searched against the `index_bge` FAISS store.
   - **For a Mixed query (e.g., Hinglish/Banglish)**: The *English* translation is converted to a 768-d vector and searches `index_nomic`. The *Native* translation is converted to a 1024-d vector and searches `index_bge`. The results from both searches are combined and deduplicated.

5. **Generation**:
   The retrieved document chunks are passed as context to the LLM alongside the original user query to generate a final, grounded answer.

## Vector Storage & Re-embedding

The system uses an **in-memory FAISS vector store**. 
- Embeddings are not persisted to disk. They live in RAM as long as the FastAPI server is running.
- **Ingestion:** Documents are loaded from `data/sample_docs.txt` automatically on server startup.
- **Re-embedding API:** If you modify `sample_docs.txt` while the server is running, you can trigger a re-embed without restarting the server. Send a `POST` request to `/re-embed`. This API clears the FAISS indices from memory, reloads `sample_docs.txt`, and re-embeds all documents from scratch.
