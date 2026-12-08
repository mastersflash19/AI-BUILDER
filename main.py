"""
main.py

FastAPI wrapper around the RAG pipeline. Same logic as gui.py, just a
different "front door" -- HTTP requests instead of a browser form.

Run with: uvicorn main:app --reload
Then open: http://127.0.0.1:8000/docs
(FastAPI auto-generates an interactive test page there -- no need to
write curl commands by hand while developing.)
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from chunking import chunk_by_paragraph
from vector_store import VectorStore
from llm_client import LLMClient
from rag_pipeline import RAGPipeline

RELEVANCE_THRESHOLD = 1.5

app = FastAPI(title="RAG Document Q&A API")

# Built once when the server starts, reused across every request -- same
# reasoning as st.session_state in the Streamlit app: loading the
# embedding model is slow, so we don't want to redo it per-request.
_store = VectorStore(persist_dir="./chroma_db")
_llm = LLMClient()
_pipeline = RAGPipeline(_store, _llm)


# --- Request/response shapes ---
# Pydantic models: FastAPI uses these to validate incoming JSON and to
# auto-generate the interactive docs. If a request doesn't match this
# shape, FastAPI rejects it automatically -- before your code even runs.
class AskRequest(BaseModel):
    question: str
    top_k: int = 3


class SourceChunk(BaseModel):
    text: str
    source: str
    distance: float


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]


@app.get("/health")
def health_check():
    """Simple endpoint to confirm the server is up and how many chunks are indexed."""
    return {"status": "ok", "indexed_chunks": _store.count()}


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a .txt file to be chunked and indexed.

    Equivalent to the file_uploader in gui.py, just reached via HTTP
    instead of a browser widget.
    """
    if not file.filename.endswith((".txt", ".md")):
        raise HTTPException(status_code=400, detail="Only .txt or .md files are supported.")

    raw_bytes = await file.read()
    text = raw_bytes.decode("utf-8")

    chunks = chunk_by_paragraph(text, max_chunk_size=500)
    _store.add_chunks(chunks, source_name=file.filename)

    return {"filename": file.filename, "chunks_indexed": len(chunks)}


@app.post("/ask", response_model=AskResponse)
def ask_question(request: AskRequest):
    """
    Ask a question against whatever documents have been indexed so far.

    Equivalent to typing into the chat_input box in gui.py.
    """
    if _store.count() == 0:
        raise HTTPException(status_code=400, detail="No documents indexed yet. Upload one first.")

    result = _pipeline.answer(request.question, top_k=request.top_k)

    relevant_sources = [
        SourceChunk(text=s["text"], source=s["source"], distance=s["distance"])
        for s in result["sources"]
        if s["distance"] <= RELEVANCE_THRESHOLD
    ]

    return AskResponse(answer=result["answer"], sources=relevant_sources)