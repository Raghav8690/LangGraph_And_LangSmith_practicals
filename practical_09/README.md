# LangGraph RAG + Conversational Memory Chatbot (`practical_09`)

Full-stack FastAPI + LangGraph + Dual-FAISS + React chatbot implementing:
- **Conversational Memory Architecture** strictly following [`conversational_memory_architecture_guide.md`](./conversational_memory_architecture_guide.md) (`users`, `conversations`, `messages`, `memories`, `faiss_id_map`, `memory_history` in SQLite + `memory.index` FAISS `IndexIDMap2(IndexFlatIP)`).
- **Document RAG Pipeline** for `.pdf` and `.docx` uploads stored in SQLite (`documents`, `document_chunks`, `rag_faiss_id_map`) and indexed in a separate FAISS index (`rag.index`) using the shared `sentence-transformers/all-MiniLM-L6-v2` embedding model.
- **Multi-Graph / Multi-Agent LangGraph Orchestration**:
  - `supervisor_router` (routes between normal chatbot+memory and Document RAG+memory)
  - `memory_retrieval_agent` subgraph (`memory.index`)
  - `rag_retrieval_agent` subgraph (`rag.index`)
  - `memory_write_agent` subgraph (Pydantic-validated extraction, deduplication, conservative updates, FAISS sync)
- **4-LLM Automatic Fallback** across all `.env` providers (`openrouter`, `groq`, `gemini`, `openai`) on rate limits, timeouts, or provider errors at every LLM touchpoint (routing, generation, streaming, extraction, conflict resolution).
- **SSE Streaming (`POST /chat/stream`)** and React UI with auto-titled chat history (named from the user's first question), PDF/DOCX uploader, and Memory Inspector.
- **Runtime LLM Selector**: pick any configured provider/model from the header; the choice is persisted to `data/llm_preference.json` and used by routing, generation, and memory extraction.
- **Stop Generation**: interrupt an in-flight streamed answer with the red Stop button; the partial answer is saved with `stopped` metadata and memory extraction is skipped for that turn.

## Running the App

### 1. Run Both Frontend + Backend (Recommended)

From the repository root or `practical_09/`:

```powershell
make dev
```

This runs FastAPI (`http://127.0.0.1:8000`) and Vite React (`http://localhost:5173`) concurrently. You can also run `make prod` to build and serve everything from FastAPI on `http://127.0.0.1:8000`.

### 2. Start Backend Only (serves API + built React UI on port 8000)

```powershell
cd C:\D-Drive\LangGraph_And_LangSmith_practicals\practical_09
..\.venv\Scripts\uvicorn.exe app.main:app --reload --port 8000
```

Open `http://127.0.0.1:8000` in your browser.

### 2. Optional: Frontend Dev Server (Hot Reload on port 5173)

```powershell
cd C:\D-Drive\LangGraph_And_LangSmith_practicals\practical_09\frontend
npm run dev
```

### 3. Run Tests

```powershell
cd C:\D-Drive\LangGraph_And_LangSmith_practicals\practical_09
..\.venv\Scripts\python.exe -m pytest -v tests
```

### 4. One-Time Memory Cleanup (existing databases)

Early versions could store the same fact under different `entity`/`memory_key`
spellings (e.g. `name` vs `user_name`). To merge those existing duplicates, stop
the server and run:

```powershell
cd C:\D-Drive\LangGraph_And_LangSmith_practicals\practical_09
..\.venv\Scripts\python.exe scripts\normalize_memories.py
```

It backs up `data/memory.db`, keeps the newest value per canonical identity,
records old → new values in `memory_history`, marks duplicates `superseded`, and
rebuilds `memory.index`.

### 5. RAG "not from documents" behavior

`RAG_MIN_SCORE` (default `0.2`) controls how similar a chunk must be before it
counts as relevant. When document RAG is used but no chunk clears the threshold,
the assistant answers from general knowledge and appends a note that the answer
is **not from the uploaded documents**; the UI shows an amber `Not from docs`
badge.

### 6. Visualize the LangGraph

```powershell
cd C:\D-Drive\LangGraph_And_LangSmith_practicals\practical_09
make graph
```

This writes Mermaid sources for all five compiled graphs to `docs/graphs/*.mmd`
(plus a renderable `docs/graphs/README.md`) and refreshes the generated diagram
block at the bottom of this README. The hand-authored end-to-end data-flow
chart lives in [`docs/graphs/data_flow.mmd`](./docs/graphs/data_flow.mmd) and is
included in both the docs page and the README block. Mermaid only — no extra
Python dependencies.

### 7. Switch the LLM model

Use the model dropdown in the top bar. It lists every provider/model configured
in `.env` (via `LLM_FALLBACK_ORDER` and the per-provider `*_MODEL` values).
Selecting one pins it as the first choice for all future calls; `Auto (fallback
order)` clears the pin. The selection is stored in `data/llm_preference.json`
and restored on startup. The per-message pill still shows the provider that
actually served each answer (including fallbacks).

API: `GET /settings/llm`, `PUT /settings/llm` (`{"label": "groq:openai/gpt-oss-120b"}`),
`DELETE /settings/llm`.

### 8. Stop generation mid-stream

While an answer is streaming, the Send button becomes a red **Stop** button.
Clicking it calls `POST /chat/stream/{stream_id}/stop`; the backend interrupts
the provider stream (even while waiting for the next token), saves the partial
answer with `metadata.stopped = true`, skips the memory-write subgraph, and
finishes with `stopped`/`done` SSE events. The message shows a `Stopped` pill.
Stopping applies to the streaming UI; the synchronous `/chat` endpoint is not
interruptible.

### 9. Image OCR Q&A

Attach up to **5 images** with the image button in the composer. Text is read
**eagerly at attach time** using the Windows built-in OCR engine
(`Windows.Media.Ocr` via the `winocr` package) — no API key, network call, or
model download is involved. Each chip shows the filename and how many
characters were recognized (`no text` when the image is blank). Send the message
to have the OCR text used as grounded context for the answer.

This requires Windows with an OCR language pack. The default language is
`en-US`. To install a pack from an elevated PowerShell:

```powershell
Add-WindowsCapability -Online -Name "Language.OCR~~~en-US~0.0.1.0"
```

`GET /health` reports OCR availability under `ocr`. The endpoints are:

| Method | Path | Purpose |
| ------ | ---- | ------- |
| `POST` | `/images/ocr` | OCR up to 5 uploaded images; returns cached results with ids |
| `DELETE` | `/images/{image_id}` | Drop a cached result when a chip is removed |

Requests to `/chat` and `/chat/stream` that include `image_ids` are routed to
the **Image OCR Q&A** graph instead of the supervisor: OCR context extraction
and memory retrieval run in parallel, then a prompt is assembled, streamed, and
followed by the usual memory write. OCR text and filenames are stored in the
user message metadata, while a compact image/character summary is stored on the
assistant message. Cached uploads expire after 30 minutes and are never written
to SQLite or FAISS.

When the combined OCR text is long, it is chunked and **map-reduced** into a
query-focused digest before prompting. Tunables (all optional):

| Env var | Default |
| ------- | ------- |
| `OCR_LANG` | `en-US` |
| `OCR_MAX_IMAGES` | `5` |
| `OCR_MAX_BYTES` | `8388608` (8 MB per image) |
| `OCR_MAX_CONCURRENCY` | `1` |
| `OCR_RETENTION_SECONDS` | `1800` |
| `OCR_SUMMARY_THRESHOLD_CHARS` | `6000` |
| `OCR_SUMMARY_CHUNK_SIZE` | `2000` |
| `OCR_SUMMARY_CHUNK_OVERLAP` | `200` |

<!-- BEGIN: LANGGRAPH_DIAGRAMS -->
## LangGraph Architecture

_Generated by `make graph` (`scripts/visualize_graph.py`). Do not edit by hand._

### Full chat graph (`POST /chat`)

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	supervisor_router(supervisor_router)
	memory_retrieval_agent(memory_retrieval_agent)
	rag_retrieval_agent(rag_retrieval_agent)
	build_prompt(build_prompt)
	response_generator(response_generator)
	memory_write_agent(memory_write_agent)
	__end__([<p>__end__</p>]):::last
	__start__ --> supervisor_router;
	build_prompt --> response_generator;
	memory_retrieval_agent --> build_prompt;
	rag_retrieval_agent --> build_prompt;
	response_generator --> memory_write_agent;
	supervisor_router -.-> build_prompt;
	supervisor_router -.-> memory_retrieval_agent;
	supervisor_router -.-> rag_retrieval_agent;
	memory_write_agent --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

### Context preparation graph (`POST /chat/stream`)

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	supervisor_router(supervisor_router)
	memory_retrieval_agent(memory_retrieval_agent)
	rag_retrieval_agent(rag_retrieval_agent)
	build_prompt(build_prompt)
	__end__([<p>__end__</p>]):::last
	__start__ --> supervisor_router;
	memory_retrieval_agent --> build_prompt;
	rag_retrieval_agent --> build_prompt;
	supervisor_router -.-> build_prompt;
	supervisor_router -.-> memory_retrieval_agent;
	supervisor_router -.-> rag_retrieval_agent;
	build_prompt --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

### Image OCR Q&A graph (`POST /chat` with `image_ids`)

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	ocr_context_agent(ocr_context_agent)
	memory_retrieval_agent(memory_retrieval_agent)
	build_ocr_prompt(build_ocr_prompt)
	response_generator(response_generator)
	memory_write_agent(memory_write_agent)
	__end__([<p>__end__</p>]):::last
	__start__ -.-> memory_retrieval_agent;
	__start__ -.-> ocr_context_agent;
	build_ocr_prompt --> response_generator;
	memory_retrieval_agent --> build_ocr_prompt;
	ocr_context_agent --> build_ocr_prompt;
	response_generator --> memory_write_agent;
	memory_write_agent --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

### OCR context preparation graph (`POST /chat/stream` with `image_ids`)

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	ocr_context_agent(ocr_context_agent)
	memory_retrieval_agent(memory_retrieval_agent)
	build_ocr_prompt(build_ocr_prompt)
	__end__([<p>__end__</p>]):::last
	__start__ -.-> memory_retrieval_agent;
	__start__ -.-> ocr_context_agent;
	memory_retrieval_agent --> build_ocr_prompt;
	ocr_context_agent --> build_ocr_prompt;
	build_ocr_prompt --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

### Data flow across the graphs

How request data, LangGraph state, agents, and stores interact end to end.

```mermaid
flowchart TD
    classDef io fill:#ecfdf5,stroke:#10b981,color:#065f46
    classDef store fill:#eef7ff,stroke:#3b82f6,color:#1e3a8a
    classDef agent fill:#f5f3ff,stroke:#8b5cf6,color:#4c1d95
    classDef llm fill:#fff7ed,stroke:#f97316,color:#7c2d12
    classDef decision fill:#fef9c3,stroke:#eab308,color:#713f12

    REQ["HTTP request<br/>message · conversation_id · document_ids · image_ids"]:::io
    RESP["HTTP response / SSE stream<br/>answer + metadata"]:::io

    subgraph OCR["Image OCR Q&A graph (image_ids present)"]
        OCRUP["POST /images/ocr<br/>winocr eagerly on attach"]:::agent
        OCRSTORE[("TTL OCR cache<br/>text + filenames")]:::store
        OCRAGENT["ocr_context_agent<br/>join OCR text / map-reduce"]:::agent
        OCRMEM["memory_retrieval_agent<br/>embed query → FAISS search"]:::agent
        OCRPROMPT["build_ocr_prompt<br/>system + memory + OCR + history"]:::agent
    end

    subgraph CP["Context preparation graph"]
        ROUTER{"supervisor_router<br/>decide use_rag / retrieve_memories"}:::decision
        RULES["Routing rules<br/>1. no documents → use_rag=false<br/>2. document_ids selected → use_rag=true<br/>3. otherwise → LLM router"]:::decision
        MEM["memory_retrieval_agent<br/>embed query → FAISS search"]:::agent
        RAG["rag_retrieval_agent<br/>embed query → FAISS search"]:::agent
        PROMPT["build_prompt<br/>system + memory + docs + history"]:::agent
    end

    subgraph GEN["Response generation"]
        LLM["response_generator<br/>4-provider fallback"]:::llm
        NOTE["if use_rag and not grounded<br/>append 'not from uploaded documents'"]:::decision
    end

    subgraph MW["Memory write graph (post-response)"]
        EXTRACT["extract_candidates<br/>LLM + existing memory snapshot"]:::llm
        HAS{"candidates?"}:::decision
        PERSIST["persist_memories<br/>dedup + conflict resolution"]:::agent
    end

    subgraph STORES["Data stores"]
        HIST[("SQLite messages<br/>recent history")]:::store
        USERMSG[("SQLite messages<br/>user turn")]:::store
        DOCS[("SQLite documents")]:::store
        MEMIDX[("FAISS memory.index")]:::store
        RAGIDX[("FAISS rag.index")]:::store
        MEMDB[("SQLite memories<br/>status=active")]:::store
        CHUNKS[("SQLite document_chunks")]:::store
        MEMHIST[("SQLite memory_history")]:::store
    end

    REQ --> HIST
    REQ --> USERMSG
    REQ --> ROUTER
    REQ -->|image_ids| OCRAGENT
    OCRUP --> OCRSTORE
    OCRSTORE --> OCRAGENT
    OCRAGENT -->|ocr_context + ocr_images| OCRPROMPT
    OCRMEM -->|retrieved_memories| OCRPROMPT
    MEMIDX --> OCRMEM
    MEMDB --> OCRMEM
    OCRPROMPT -->|prompt_messages| LLM
    RULES -.-> ROUTER
    HIST --> ROUTER
    DOCS --> ROUTER
    ROUTER -->|use_rag=true| RAG
    ROUTER -->|retrieve_memories=true| MEM
    ROUTER -->|no retrieval needed| PROMPT

    MEM --> MEMIDX
    MEM --> MEMDB
    MEM -->|retrieved_memories| PROMPT

    RAG --> RAGIDX
    RAG --> CHUNKS
    RAG -->|retrieved_chunks above RAG_MIN_SCORE| PROMPT

    PROMPT -->|prompt_messages + rag_grounded| LLM
    LLM --> NOTE
    NOTE --> RESP

    USERMSG --> EXTRACT
    LLM -.->|assistant response| EXTRACT
    EXTRACT --> HAS
    HAS -->|yes| PERSIST
    HAS -->|no| RESP
    PERSIST --> MEMDB
    PERSIST --> MEMHIST
    PERSIST --> MEMIDX
    PERSIST -->|saved and updated memories| RESP

    STREAM["Streaming variant<br/>context_prep_graph → SSE tokens via llm_service.astream_tokens → memory_write_graph"]:::io
    PROMPT -.-> STREAM
    STREAM -.-> RESP
```

Subgraph diagrams (memory retrieval, document RAG retrieval, memory write)
are available as `.mmd` files in [`docs/graphs/`](./docs/graphs/).
<!-- END: LANGGRAPH_DIAGRAMS -->
