# LangGraph & LangSmith Practicals

Hands-on exercises for learning how LangGraph executes workflows. Practical 01 is fully
LLM-free and deterministic; practical 02 adds optional Groq/OpenRouter/Gemini/OpenAI
integration with runtime failover and Pydantic-validated output; practical 03 adds query
classification, conditional routing, a review loop, and `Send`-based parallel subtasks;
practical 04 adds calculator, weather, and DuckDuckGo search tools, a prebuilt ReAct agent,
tool error handling, execution limits, and tool-call tracing; practical 05 builds a stateful
conversational chatbot with `MessagesState`, `thread_id`s, SQLite checkpointing, state
inspection, and `SqliteStore` long-term memory for user preferences; practical 06 adds
human-in-the-loop approvals with `interrupt()`/`Command(resume=...)`, email and financial
transaction simulations, rejection/modification workflows, and feedback-driven improvement.
State is a `TypedDict` (or `MessagesState`) throughout.

## Setup (one time)

The course uses a single shared virtualenv at the repository root, created with Python 3.11:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Start JupyterLab from the repository root and select the `.venv` kernel in the notebook:

```powershell
.venv\Scripts\jupyter.exe lab
```

### LLM credentials (practical 02+)

Copy `.env.example` to `.env` at the repository root and fill only the provider you use.
The `.env` file is gitignored; API keys are never printed in notebooks.

```powershell
Copy-Item .env.example .env
```

Set `LLM_FALLBACK_ORDER` to an ordered list such as
`openrouter:nvidia/nemotron-3-ultra-550b-a55b:free,groq:openai/gpt-oss-120b,gemini:gemini-3.6-flash`,
then fill the matching keys (`OPENROUTER_API_KEY`, `GROQ_API_KEY`, `GEMINI_API_KEY`). Use
exact API slugs, not display names. Candidates without a key are skipped; if the active
model fails, the router switches to the next one automatically. With no valid keys,
practical 02 runs in a deterministic demo mode.

Set `LLM_TEMPERATURE` globally or append `@temperature` to one candidate, for example
`openrouter:nvidia/nemotron-3-ultra-550b-a55b:free@0.2`. `LLM_TIMEOUT_SECONDS` defaults to
5; a model that takes longer is skipped for the next candidate. `LLM_STRICT_MODE=true` rejects
unknown providers and display-style or malformed model IDs. An unrecognized model slug is
verified by the provider on the first call and raises an error instead of returning a
fallback answer. Set `ALLOW_UNKNOWN_MODELS=true` only while experimenting. `MAX_REVISIONS`
defaults to 2 and caps practical 03's review loop. After editing `.env`, run the notebook's
**Runtime reconfiguration** cell.

### Tools and tracing (practical 04+)

Practical 04 uses `ddgs` for DuckDuckGo search and Open-Meteo for live weather (no key
needed). `MAX_TOOL_CALLS` caps tool executions. There is no offline demo fallback: when a
tool or model call fails, the notebook surfaces the error message instead of fabricating
results. LangSmith tracing is optional: set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY`,
and pick a project with `LANGSMITH_PROJECT` (default `langgraph-practicals`). Without a key,
the notebook prints a local trace table instead.

### Memory and persistence (practical 05+)

Practical 05 uses `langgraph-checkpoint-sqlite`. **Short-term (thread-level) memory** is the
`MessagesState` conversation saved by a **checkpointer** under a `thread_id`; it lasts as long
as that thread. **Long-term (cross-thread) memory** is application data saved in a LangGraph
**Store** namespaced by `user_id`; it is shared across threads and survives restarts.
`SqliteSaver` persists checkpoints to `practical_05/checkpoints.sqlite`; `SqliteStore` persists
preferences to `practical_05/store.sqlite` (both gitignored). Run the setup cells first, then use
the visible `input()` prompts below each cell to enter the thread ID, user ID, and each chat
message; rerun the chat cell for every turn and every turn is saved. Restarting the kernel and
resuming with the same `thread_id` restores the checkpointed messages; a new thread for the same
user still sees stored preferences via the Store. The final cell clears checkpoint and profile rows
for repeat testing. No offline fallback: if the model is unavailable, the notebook prints an
`ERROR:` message and continues.

### Human approvals (practical 06)

Practical 06 pauses important actions with `interrupt()` and resumes the same thread with
`Command(resume=...)`. The email graph drafts a message, asks for approval, and supports
approve, reject, modify, and post-send feedback paths. The financial graph validates an
amount, asks for approval, and supports modification of amount/payee/note before execution.
Both sending and transferring are simulated only: no SMTP or payment API is called.
Checkpoints and feedback use `InMemorySaver`/`InMemoryStore`, so they survive cell reruns but
not a kernel restart. Revision loops are capped by `MAX_REVISIONS`.

## Practicals

| Folder | Notebook | Focus | Status |
| --- | --- | --- | --- |
| `practical_01` | `practical_01.ipynb` | Sequential graph with three nodes | Done |
| `practical_02` | `practical_02.ipynb` | Multi-provider QA graph, runtime model failover, temperature controls, strict config validation, sentiment/intent nodes, dynamic prompts, Pydantic JSON + fallback | Done |
| `practical_03` | `practical_03.ipynb` | Query classification, conditional routing, review loop, `Send` parallel subtasks, and result aggregation | Done |
| `practical_04` | `practical_04.ipynb` | Calculator, weather, and DuckDuckGo tools; prebuilt ReAct agent; tool error handling, execution limits, and tool-call tracing | Done |
| `practical_05` | `practical_05.ipynb` | Interactive stateful chatbot with `input()` prompts, `MessagesState`, thread IDs, separate-user isolation, SQLite checkpointing, restart/resume, state inspection, and `SqliteStore` long-term preferences | Done |
| `practical_06` | `practical_06.ipynb` | Human-in-the-loop approvals with `interrupt()`/`Command(resume=...)`, email drafting, simulated financial transfers, rejection/modification workflows, and human feedback memory | Done |
| `practical_07` | `practical_07.ipynb` | Multi-agent research & content generation system with Supervisor delegation, compiled Researcher/Analyst/Writer/Reviewer subgraphs, parallel `Send` fan-out, output aggregation, review/feedback loop, and per-agent execution tracing | Done |
| `practical_08` | `practical_08.ipynb` | Streaming LLM tokens, intermediate graph updates, async execution, `RetryPolicy` with simulated API failures, Groq ↔ OpenRouter fallback, rate-limit handling, execution timeouts, failure logging, and sync vs. async benchmarking | Done |

## Concept map

- **State** — a `TypedDict` describing the data carried through the graph.
- **Node** — a pure Python function receiving state and returning a partial state update.
- **Edge** — the connection that decides which node runs next (`START` and `END` are sentinels).
- **Reducer** — a rule for merging repeated updates into one field (e.g. appending to a list).
- **Conditional edge** — a router function that selects the next node from state values.
- **Tool** — a typed function the model can call; `@tool` exposes its name, description, and schema.
- **ReAct agent** — a loop where the model reasons, calls tools, observes results, and repeats until it answers.
- **Execution limit** — a hard cap on tool calls and graph steps that stops runaway loops.
- **Trace** — the recorded sequence of model decisions, tool calls, arguments, status, and latency.
- **Checkpointer** — persists graph state snapshots per `thread_id` for short-term, thread-scoped memory.
- **Thread** — a conversation keyed by `thread_id`; each thread has its own checkpoint history.
- **Short-term memory** — conversation state kept within a single thread (lost if not persisted).
- **Long-term memory** — durable key-value data in a `Store` shared across threads.
- **Store** — namespaced key-value memory (e.g. `(user_id, "preferences")`); `SqliteStore` persists it.
- **Namespace** — a tuple key prefix isolating memory per user/topic (e.g. `("alice", "preferences")`).
- **Human-in-the-loop** — a workflow that pauses for human authorization before an important action.
- **Interrupt** — `interrupt(value)` stores a resumable request in the checkpoint and pauses the node.
- **Resume** — `graph.invoke(Command(resume=payload), config=config)` continues a paused thread with the human decision.
- **Visualization** — `graph.get_graph().draw_mermaid()` for offline text; `draw_mermaid_png()`
  for an image when network access is available.

Expected outcome: understand how LangGraph schedules nodes, merges state, routes execution,
renders architecture, lets an LLM select and call tools inside a traced agent loop, and pauses
important actions for human approval before any simulated side effect occurs.
