# LangGraph & LangSmith Practicals

Hands-on exercises for learning how LangGraph executes workflows. Practical 01 is fully
LLM-free and deterministic; practical 02 adds optional Groq/OpenRouter/Gemini/OpenAI
integration with runtime failover and Pydantic-validated output; practical 03 adds query
classification, conditional routing, a review loop, and `Send`-based parallel subtasks.
State is a `TypedDict` throughout.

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

## Practicals

| Folder | Notebook | Focus | Status |
| --- | --- | --- | --- |
| `practical_01` | `practical_01.ipynb` | Sequential graph with three nodes | Done |
| `practical_02` | `practical_02.ipynb` | Multi-provider QA graph, runtime model failover, temperature controls, strict config validation, sentiment/intent nodes, dynamic prompts, Pydantic JSON + fallback | Done |
| `practical_03` | `practical_03.ipynb` | Query classification, conditional routing, review loop, `Send` parallel subtasks, and result aggregation | Done |
| `practical_04` | `practical_04.ipynb` | State with multiple fields | Planned |
| `practical_05` | `practical_05.ipynb` | Reducer that appends to a list | Planned |
| `practical_06` | `practical_06.ipynb` | Conditional execution based on state values | Planned |
| `practical_07` | `practical_07.ipynb` | Visualizing the graph architecture | Planned |

## Concept map

- **State** — a `TypedDict` describing the data carried through the graph.
- **Node** — a pure Python function receiving state and returning a partial state update.
- **Edge** — the connection that decides which node runs next (`START` and `END` are sentinels).
- **Reducer** — a rule for merging repeated updates into one field (e.g. appending to a list).
- **Conditional edge** — a router function that selects the next node from state values.
- **Visualization** — `graph.get_graph().draw_mermaid()` for offline text; `draw_mermaid_png()`
  for an image when network access is available.

Expected outcome: understand how LangGraph schedules nodes, merges state, routes execution,
and renders architecture without depending on an LLM.
