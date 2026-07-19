# hrms-chatbot backend

Minimal backend for the TapplentChat mobile module. Serves the exact API
contract the app expects: streaming chat (`/api/chat/stream`), PDF
ingestion by URL or upload, and a source list for the "Manage Docs" screen.

- LLM: local [Ollama](https://ollama.com) (`llama3.2` by default) — no API key needed.
- Retrieval: PDFs are parsed and chunked, then matched against the question
  with TF-IDF + cosine similarity (no embedding model required). This is a
  lightweight first pass, not a full vector-embedding RAG pipeline.
- Storage: SQLite file + uploaded PDFs under `./data` (bind-mounted, persists across restarts).

## Run

```bash
cd hrms-chatbot
cp .env.example .env   # adjust OLLAMA_MODEL if you want a different model
docker compose up -d
```

First run downloads the Ollama image and pulls the model (~2GB) — check progress with:

```bash
docker compose logs -f ollama-pull
```

Once `ollama-pull` exits successfully, the API is ready at `http://localhost:8000/api`.

## Verify

```bash
curl http://localhost:8000/api/health
curl http://localhost:8000/api/chat/config
curl -N -X POST http://localhost:8000/api/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"question":"What is the leave policy?","top_k":5}'
```

## Reachability from the mobile app

The mobile app's `apiUrl` must point at this machine's LAN IP (not `localhost`)
when running on a physical device, e.g. `http://192.168.2.231:8000/api`.
See `src/TapplentChat/INTEGRATION.md` in the mobile repo for per-platform values.
