# LangGraph & LangSmith Practicals

Hands-on exercises for learning how LangGraph executes workflows. Practical 01 is fully
LLM-free and deterministic; practical 02 adds optional Groq/OpenRouter integration with
Pydantic-validated output. State is a `TypedDict` throughout.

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

Set `LLM_PROVIDER=groq` with `GROQ_API_KEY`, or `LLM_PROVIDER=openrouter` with
`OPENROUTER_API_KEY`. Without a valid key, practical 02 runs in a deterministic demo mode.

## Practicals

| Folder | Notebook | Focus | Status |
| --- | --- | --- | --- |
| `practical_01` | `practical_01.ipynb` | Sequential graph with three nodes | Done |
| `practical_02` | `practical_02.ipynb` | Groq/OpenRouter QA graph, sentiment/intent nodes, dynamic prompts, Pydantic JSON + fallback | Done |
| `practical_03` | `practical_03.ipynb` | Passing information between nodes via shared state | Planned |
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
