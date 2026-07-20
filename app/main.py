import json
import os
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from . import database, ingest, llm, retrieval
from .schemas import ChatConfig, ChatRequest, IngestResponse, IngestUrlRequest

app = FastAPI(title="hrms-chatbot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path(__file__).resolve().parent.parent / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@app.on_event("startup")
def on_startup():
    database.init_db()


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/chat/config", response_model=ChatConfig)
def chat_config():
    return ChatConfig(provider="ollama", model=llm.OLLAMA_MODEL)


DEFAULT_SUGGESTIONS = [
    "What can you help me with?",
    "How do I upload a policy document?",
]

_suggestions_cache = {"signature": None, "questions": []}


@app.get("/api/chat/suggestions")
async def chat_suggestions(count: int = 8):
    sources = database.list_sources()
    ready = [s for s in sources if s["status"] == "ready"]

    if not ready:
        return {"questions": DEFAULT_SUGGESTIONS}

    signature = tuple(sorted(s["id"] for s in ready))
    if _suggestions_cache["signature"] == signature and _suggestions_cache["questions"]:
        return {"questions": _suggestions_cache["questions"]}

    rows = database.all_chunks_with_source()
    context = "\n\n".join(r["text"] for r in rows[:20])[:4000]

    questions = await llm.generate_questions(context, count) if context else []
    if not questions:
        return {"questions": DEFAULT_SUGGESTIONS}

    _suggestions_cache["signature"] = signature
    _suggestions_cache["questions"] = questions
    return {"questions": questions}


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest):
    async def event_source():
        try:
            sources = await retrieval.search(req.question, req.top_k)
            yield f"data: {json.dumps({'type': 'sources', 'content': sources})}\n\n"

            context = "\n\n".join(
                f"[{s['source_name']}, page {s['page_number']}]: {s['excerpt']}" for s in sources
            )

            async for token in llm.stream_answer(req.question, context):
                yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"

            yield "data: [DONE]\n\n"
        except Exception as exc:  # noqa: BLE001
            yield f"data: {json.dumps({'type': 'error', 'content': str(exc)})}\n\n"

    return StreamingResponse(event_source(), media_type="text/event-stream")


async def _process_source(source_id: int, pdf_bytes: bytes):
    try:
        raw_chunks = ingest.pdf_to_chunks(pdf_bytes)
        if not raw_chunks:
            database.update_source_status(source_id, "error", error_message="No extractable text found in PDF")
            return

        embeddings = await llm.embed_texts([text for _, text in raw_chunks])
        if len(embeddings) != len(raw_chunks):
            database.update_source_status(source_id, "error", error_message="Embedding generation failed")
            return

        chunks = [(page, text, embedding) for (page, text), embedding in zip(raw_chunks, embeddings)]
        database.add_chunks(source_id, chunks)
        database.update_source_status(source_id, "ready", chunk_count=len(chunks))
    except Exception as exc:  # noqa: BLE001
        database.update_source_status(source_id, "error", error_message=str(exc))


async def _process_url_source(source_id: int, url: str):
    database.update_source_status(source_id, "processing")
    try:
        pdf_bytes = await ingest.download(url)
    except Exception as exc:  # noqa: BLE001
        database.update_source_status(source_id, "error", error_message=f"Download failed: {exc}")
        return
    await _process_source(source_id, pdf_bytes)


@app.post("/api/ingest", response_model=IngestResponse)
async def ingest_url(req: IngestUrlRequest, background_tasks: BackgroundTasks):
    name = req.name or req.url.rsplit("/", 1)[-1] or "document.pdf"
    source_id = database.create_source(req.url, name)
    background_tasks.add_task(_process_url_source, source_id, req.url)
    return IngestResponse(message="Ingestion started", source_id=source_id)


@app.post("/api/ingest/upload", response_model=IngestResponse)
async def ingest_upload(background_tasks: BackgroundTasks, file: UploadFile, name: str = Form(None)):
    display_name = name or file.filename
    dest = UPLOAD_DIR / file.filename
    contents = await file.read()
    dest.write_bytes(contents)

    source_id = database.create_source(str(dest), display_name)
    database.update_source_status(source_id, "processing")
    background_tasks.add_task(_process_source, source_id, contents)
    return IngestResponse(message="Ingestion started", source_id=source_id)


@app.get("/api/sources")
def list_sources():
    return database.list_sources()


@app.get("/api/sources/{source_id}/status")
def source_status(source_id: int):
    source = database.get_source(source_id)
    if not source:
        raise HTTPException(status_code=404, detail="Source not found")
    return source


@app.delete("/api/ingest/{source_id}")
def delete_ingest(source_id: int):
    source = database.get_source(source_id)
    if not source:
        raise HTTPException(status_code=404, detail="Source not found")
    database.delete_source(source_id)
    return {"message": "Deleted"}
