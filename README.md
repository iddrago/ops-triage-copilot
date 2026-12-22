# ops-triage-copilot

![Retrieval Eval Gate](https://github.com/iddrago/ops-triage-copilot/actions/workflows/eval.yml/badge.svg)

A human-in-the-loop (HITL) AI triage agent for GitHub issues using **Qdrant hybrid search** (BGE-small + BM25), **cross-encoder reranking**, **FastMCP** tools, **LangGraph** `interrupt()` approval gates, **SQLite** audit logging, and **CI-gated retrieval evals**.

Indexed against real `langchain-ai/langgraph` issues.

---

## Architecture

1. **Ingestion (`src/ingest_github.py`):** Fetches GitHub issues using `GITHUB_TOKEN` from `.env`, storing structured metadata in SQLite (`data/triage.db`) and full text in `data/issues_corpus.jsonl`.
2. **Hybrid Retrieval (`src/retriever.py`):** Indexes issues in local Qdrant using dense BGE-small embeddings + sparse BM25 vectors, fused and reranked with a cross-encoder.
3. **Tool Layer (`src/mcp_server.py`):** Exposes typed MCP tools over `stdio`, separating read-only search (`search_similar_issues`) from state-changing writes (`apply_triage_decision`).
4. **Agent Orchestration (`src/agent.py`):** Runs a LangGraph ReAct loop backed by Groq (`openai/gpt-oss-120b`) with:
   - A `recursion_limit=8` safety cage and duplicate read-call guard.
   - A HITL `interrupt()` gate before any write tool executes.
   - Idempotent write handling so approved writes replay cleanly after resume.
   - Optional Langfuse tracing when `LANGFUSE_PUBLIC_KEY` is configured.
5. **Audit Log:** Approved triage decisions (labels, duplicate issue ID, root-cause summary, operator, timestamp) are persisted to `triage_audit_log` in SQLite.
6. **CI Eval Gate (`.github/workflows/eval.yml`):** Rebuilds the Qdrant index on every push/PR to `main` and runs `evals/run_eval.py`.

---

## Retrieval Eval Baseline

Evaluated against `evals/golden_dataset.jsonl` (4 starter cases: 3 real bug reports + 1 out-of-domain refusal test).

| Metric | Score | CI Threshold |
| :--- | :---: | :---: |
| **Hit Rate@3** | **1.00** | >= 0.75 |
| **MRR** | **1.00** | — |
| **Refusal Accuracy** | **1.00** | >= 1.00 |

---

## Project Structure

```text
ops-triage-copilot/
├── .github/workflows/eval.yml   # CI retrieval evaluation gate
├── data/
│   └── issues_corpus.jsonl      # Indexed GitHub issue corpus
├── evals/
│   ├── golden_dataset.jsonl     # Evaluation test cases
│   └── run_eval.py              # Hit Rate@3, MRR & refusal evaluator
├── src/
│   ├── agent.py                 # LangGraph agent with HITL interrupt()
│   ├── ingest_github.py         # GitHub issue ingestion script
│   ├── mcp_server.py            # FastMCP tool server (stdio)
│   └── retriever.py             # Qdrant hybrid search + cross-encoder
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Quickstart

### 1. Clone & install
```bash
git clone https://github.com/iddrago/ops-triage-copilot.git
cd ops-triage-copilot
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment variables
Create a `.env` file in the repo root (ignored by Git):

```env
GROQ_API_KEY=gsk_your_key_here
GITHUB_TOKEN=ghp_your_token_here

# Optional: Langfuse observability
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com
```

### 3. Build the local Qdrant index & run evals
```bash
HF_HUB_DISABLE_PROGRESS_BARS=1 python -c "import sys; sys.path.insert(0, 'src'); from retriever import HybridRetriever; r = HybridRetriever(); r.build_index(); r.client.close()"
HF_HUB_DISABLE_PROGRESS_BARS=1 python evals/run_eval.py
```

### 4. Run the triage agent
```bash
HF_HUB_DISABLE_PROGRESS_BARS=1 python src/agent.py
```

The agent retrieves the closest matching issue, pauses at `[__interrupt__]` with the proposed labels and root-cause summary, and commits the decision to `triage_audit_log` only after you enter `y`.

Inspect the audit log:
```bash
sqlite3 data/triage.db "SELECT * FROM triage_audit_log;"
```