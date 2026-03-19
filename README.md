# IM Learning – Multimodal RAG Backend

A FastAPI backend that lets students ask questions about an Information Management textbook using Retrieval-Augmented Generation (RAG).

## Architecture

```
PDF (ingested once)
       │
       ▼
┌─────────────────────────────────────────────────────┐
│                  Ingestion Pipeline                  │
│  1. Parse TOC  →  identify subchapter modules        │
│  2. Extract text  →  chunk into 300–500 word pieces  │
│  3. Extract images  →  generate BLIP descriptions    │
│  4. Embed everything  →  build FAISS index           │
│  5. Save JSON metadata  (modules / chunks / images)  │
└─────────────────────────────────────────────────────┘
       │  (written once to index/)
       ▼
┌─────────────────────────────────────────────────────┐
│                  FastAPI Runtime                     │
│  POST /chat  →  embed query  →  FAISS search         │
│               →  assemble context  →  LLM answer    │
│  GET  /modules  →  list knowledge modules            │
│  GET  /health   →  liveness + index-ready check      │
│  POST /modules/build  →  trigger re-ingestion        │
└─────────────────────────────────────────────────────┘
```

The PDF is **never** read at query time.

---

## Project Structure

```
im-learning-mvp/
├── backend/
│   ├── ingestion/
│   │   ├── ingest_book.py      ← one-time ingestion pipeline
│   │   ├── extract_images.py   ← image extraction + BLIP captioning
│   │   └── chunk_text.py       ← overlapping word-based chunking
│   ├── rag/
│   │   ├── embedder.py         ← SentenceTransformer + CLIP wrappers
│   │   ├── vector_store.py     ← FAISS IndexFlatIP + metadata
│   │   └── retrieval.py        ← end-to-end query pipeline
│   └── app/
│       ├── main.py             ← FastAPI app factory
│       └── routes/
│           ├── chat.py         ← POST /chat
│           ├── modules.py      ← GET /modules, POST /modules/build
│           └── health.py       ← GET /health
├── data/
│   └── book.pdf                ← place the textbook here
├── images/                     ← extracted page images (auto-created)
├── index/                      ← FAISS index + JSON metadata (auto-created)
│   ├── modules.json
│   ├── chunks.json
│   ├── images.json
│   ├── vector.index
│   └── vector_metadata.json
└── requirements.txt
```

---

## Setup

### 1. Create & activate virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

> **Note:** `torch` and `torchvision` download can be large (~2 GB with CUDA builds).
> For CPU-only inference use:
> ```powershell
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
> pip install -r requirements.txt
> ```

### 3. Place the PDF

Copy your Information Management textbook to:

```
data/book.pdf
```

---

## Running the Ingestion Pipeline

Run **once** (or whenever the book changes):

```powershell
# From the repo root
python -m backend.ingestion.ingest_book
```

Optional flags:
```
--pdf  PATH      Path to PDF (default: data/book.pdf)
--no-vision      Skip BLIP image description generation (faster, no descriptions)
```

This writes all index files under `index/` and extracted images under `images/`.
**Re-running is safe** – all outputs are overwritten deterministically.

---

## Starting the API Server

```powershell
uvicorn backend.app.main:app --reload --port 8000
```

Interactive API docs: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## API Reference

### `GET /health`
Returns server status and whether the knowledge index is ready.

```json
{ "status": "ok", "index_ready": true }
```

### `GET /modules`
Lists all subchapter modules extracted from the textbook.

### `POST /modules/build`
Triggers the ingestion pipeline as a background task.  
Requires `data/book.pdf` to be present.

### `POST /chat`
Main Q&A endpoint.

**Request:**
```json
{
  "question": "What is an information system?",
  "top_k_chunks": 5,
  "top_k_images": 3
}
```

**Response:**
```json
{
  "answer": "...",
  "used_modules": [
    { "module_id": "...", "title": "Introduction to IS", "chapter_title": "Chapter 1", "start_page": 1, "end_page": 18 }
  ],
  "related_images": [
    { "image_id": "...", "page": 5, "file_path": "images/abc.png", "caption": "Figure 1.1", "description": "a diagram showing ...", "score": 0.87 }
  ],
  "chunks_used": [...]
}
```

> **LLM integration:** The `_generate_answer` stub in `backend/app/routes/chat.py` returns the raw retrieved context.  
> Replace it with an OpenAI / local-LLM call to generate real answers.

---

## Embedding Models

| Purpose | Model |
|---|---|
| Text chunks + image descriptions | `sentence-transformers/all-MiniLM-L6-v2` (384-dim) |
| Image visual embeddings | `openai/clip-vit-base-patch32` (512-dim) |
| Image captioning | `Salesforce/blip-image-captioning-base` |

Models are downloaded automatically from Hugging Face on first use.
