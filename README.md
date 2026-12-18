# Papeer

Papeer is a Streamlit research assistant backed by a FastAPI service. The Streamlit
application communicates with the API over HTTP; the API owns session persistence,
document ingestion, vector search, and the LangGraph RAG pipeline.

## LangGraph workflow

The router chooses retrieval, claim verification, or a direct answer. For retrieval,
the agent selects one tool per turn: the current session's Pinecone namespace or
Tavily web search. Retrieved context is checked for relevance; an irrelevant result
can trigger one query rewrite before answer generation.

```mermaid
flowchart TD
    START([Start]) --> router{Route question}
    router -->|retrieve| agent[Retrieval agent]
    router -->|verify_claim| verify[Verify claim]
    router -->|direct_answer| answer[Generate answer]

    agent -->|tool call| retrieval[Retrieve context<br/>Pinecone or Tavily]
    retrieval --> agent
    agent -->|no tool call| relevance{Relevant context?}
    agent -->|attempt limit reached<br/>with no pending tool| answer

    relevance -->|relevant or rewrite already used| answer
    relevance -->|not relevant; first retry| rewrite[Rewrite query]
    rewrite --> agent

    verify --> answer
    answer --> END([End])
```

## Run locally

Configure `GOOGLE_API_KEY`, `TAVILY_API_KEY`, `PINECONE_API_KEY`, and `PINECONE_INDEX_NAME`
in the project-root `.env` file. Keep that file private.

Install the dependencies from `requirements.txt`, then start the API and UI in
separate terminals from the repository root:

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

The Streamlit client defaults to `http://127.0.0.1:8000`. Set `PAPEER_API_URL`
to use a different API address. Configure browser origins with the comma-separated
`PAPEER_CORS_ORIGINS` environment variable. Session metadata is stored in
`sessions.sqlite3`; the API imports existing entries from `sessions.json` on startup.
Graph checkpoints remain in `checkpoints.db`.

The API exposes OpenAPI documentation at `http://127.0.0.1:8000/docs`, a
liveness check at `/api/health`, and a dependency readiness check at `/api/ready`.
When a provider explicitly reports exhausted credits/quota, the API returns a
safe error code and the Streamlit UI asks the user to wait for the quota refill.
Transient HTTP 429 rate limits are reported separately.

## Security and deployment

This API currently has **no authentication or user-level authorization**. It is
for trusted local use only and must not be exposed to the public internet. Before
deploying it for multiple users, add authentication and per-user session/document
authorization, rate limits, request-size limits at the reverse proxy, and SSRF
protections for URL ingestion. SQLite-backed sessions and checkpoints are suitable
for a single-node deployment, not horizontal scaling.


<!-- uv run --no-sync python evaluate.py -->