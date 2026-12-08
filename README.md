# RAG Engine

Ask questions about a set of documents or a SQL database and get answers with citations that are
checked against the source. Each retrieval technique can be switched on or off, so you can see what
it changes.

- **Code:** https://github.com/Yash-Lalwani/RAG-Engine
- **Online demo:** https://yash-rag-engine.streamlit.app (needs an access code)

The demo data is 47 pages of Kubernetes documentation and a small database of made-up cluster data.

## What it does

1. A **router** decides whether a question needs the documents, the database, or both.
2. **Hybrid search** combines dense embeddings with BM25 keyword search, using Reciprocal Rank Fusion.
3. A **cross-encoder** reranks the 20 best candidates and keeps 5.
4. **CRAG** grades those passages and drops the weak ones.
5. GPT-4o writes the **answer with citations**, and every cited statement is checked.
6. Database questions become **SQL** that runs only after you approve it.

**HyDE** (search with hypothetical answers) and **Self-RAG** (score the answer and retry once) are
optional and off by default.

## Run it locally

You need [Docker](https://www.docker.com/) (running), [uv](https://docs.astral.sh/uv/), an OpenAI API
key with credits, and about 1.5 GB of space for models plus the Python packages. uv installs Python
3.12 for you. Ports 5432, 6333, 8000 and 8501 must be free.

**1. Get the code and install it**

```bash
git clone https://github.com/Yash-Lalwani/RAG-Engine.git
cd RAG-Engine
uv sync
cp .env.example .env
```

Open `.env` and set `OPENAI_API_KEY`. Everything else works as it is.

**2. Start the databases and load the demo data**

```bash
docker compose up -d --wait qdrant postgres
uv run python scripts/seed_demo.py
```

The second command downloads the models on its first run and then indexes the 47 documents. It costs
a few cents at most and is safe to run again.

**3. Start the Engine** and leave it running

```bash
uv run python -m rag_engine.mcp_server
```

It is ready when you see `Uvicorn running on http://0.0.0.0:8000`. A warning about the `change-me`
API key is fine on your own machine.

**4. Start the web page** in a second terminal

```bash
uv run --no-project --with-requirements frontend/requirements.txt streamlit run frontend/app.py --server.address localhost
```

Open http://localhost:8501. There is no access code when you run it locally. Pick a test question,
press **Ask**, and compare the answer with the expected one.

To stop everything, press Ctrl+C in both terminals and run `docker compose down`.

### If something goes wrong

| Problem | Fix |
|---|---|
| `insufficient_quota` or "no credits remaining" | Add credits to the OpenAI account that owns the key. |
| "No response from the Engine" on the page | Step 3 is not running yet, or is still loading models. |
| "Unauthorized" on the page | You changed `ENGINE_API_KEYS`. Set `ENGINE_API_KEY` to the new key before step 4. |
| "port is already allocated" | Another program uses one of the ports above. Stop it and try again. |

## Tests

```bash
uv run pytest                  # unit tests: no Docker, no API key, a few seconds
uv run pytest -m integration   # needs the databases from step 2
uv run pytest -m llm           # calls OpenAI, costs a little
```

## Evaluation

40 questions with reference answers (`eval/goldens.yaml`) are run under eight configurations, with 150
Wikipedia articles added as distractors.

```bash
uv run python scripts/build_noise_corpus.py   # download the Wikipedia articles
uv run python scripts/seed_demo.py            # index them next to the Kubernetes docs
uv run python eval/run_eval.py --limit 5      # quick check on five questions
uv run python eval/run_eval.py                # full run: about $2.30 and 50 minutes
```

Each run replaces `eval/results/summary.md`. Results of the October 13, 2026 run:

| Configuration | Recall@5 | MRR | Faithfulness |
|---|---|---|---|
| Dense | 0.769 | 0.739 | 0.925 |
| BM25 | 0.694 | 0.664 | 0.949 |
| Hybrid | 0.790 | 0.742 | 0.946 |
| Hybrid + rerank | 0.823 | 0.823 | 0.942 |
| + HyDE | 0.871 | 0.855 | 0.931 |
| + CRAG | 0.823 | 0.823 | 0.942 |
| + Self-RAG | 0.806 | 0.823 | 0.949 |
| All techniques | 0.855 | 0.855 | 0.923 |

This is one run on a small test set. One question is worth about 0.03 recall, so small differences do
not mean much.

## Where things are

```
src/rag_engine/retrieval/    embeddings, hybrid search, rank fusion, HyDE, reranking
src/rag_engine/grading/      CRAG, Self-RAG, citation checks
src/rag_engine/generation/   prompts and cited answers
src/rag_engine/sql/          Text2SQL and its safety checks
src/rag_engine/graph/        connects the steps for a full answer
src/rag_engine/mcp_server.py the server (Model Context Protocol) that the web page talks to
frontend/                    the web page
eval/                        questions, metrics and results
```

## AI disclosure

The code was mainly written with AI (Claude Code), in phases that I checked, corrected and improved
before moving on. The ideas, methodology and design decisions are mine. AI also helped with the
wording of this README.

## Data

The documents in `data/k8s_docs/` are from the [Kubernetes documentation](https://kubernetes.io/docs/),
© The Kubernetes Authors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Wikipedia text is
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) and is downloaded, not included. The
data in `data/sql/` is synthetic.
