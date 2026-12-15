# VoxForte

Chat, document Q&A (RAG) and speech assistant over a library of technical device manuals.
One Rust binary (axum + rig), PostgreSQL with pgvector, Claude for answers, Voyage for embeddings,
whisper.cpp for speech-to-text and Piper for text-to-speech.

## Run

```bash
cp .env.example .env            # fill in ANTHROPIC_API_KEY and VOYAGE_API_KEY
docker compose up -d            # app + pgvector database
curl localhost:8000/health
```

On first start the manuals in `data/manuals` are indexed automatically when the `chunks` table is empty.
Re-index by hand: `voxforte ingest --dir data/manuals [--force]`.

| Variable | Default | Meaning |
|---|---|---|
| `ANTHROPIC_API_KEY` | – | required for Chat / RAG / Speech |
| `VOYAGE_API_KEY` | – | required for embeddings |
| `DATABASE_URL` | – | PostgreSQL with the `vector` extension |
| `ANTHROPIC_MODEL` | `claude-sonnet-5-5` | model used for answers |
| `VOYAGE_MODEL` | `voyage-3.5` | embedding model (1024 dimensions) |
| `RAG_TOP_K` | `5` | chunks passed to the LLM |
| `RAG_MIN_SCORE` | `0.49` | minimum best cosine score, otherwise abstain |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `120` | characters per chunk / shared between neighbours |
| `MAX_INPUT_CHARS` | `4000` | longest accepted question or message |
| `HISTORY_MESSAGES` | `10` | most recent messages of a session sent to the model |
| `LLM_TIMEOUT_SECS` | `60` | hard limit for one model turn |

Keys are read from the environment only. They are never written to logs, images or the repository.

## `POST /api/rag`

```bash
curl -s localhost:8000/api/rag -H 'content-type: application/json' \
  -d '{"question": "How do I reset the fixture to factory default settings?"}'
```

Response: `answer`, `abstained`, `citations` (`n`, `filename`, `page`, `chunk_id`, `snippet`; only chunks the
answer actually cites) and `intermediate` (`chunks` with `vector_score`, `text_score`, `rrf`, `content`;
`timings_ms` per stage; `model`; `usage`).

* Empty question: `400`. Longer than `MAX_INPUT_CHARS`: `413`. Neither calls any external service.
* Note: `/api/rag` does not apply `LLM_TIMEOUT_SECS` yet (only chat and speech do); a slow model call is
  bounded by the HTTP client only.
* **Abstain in two layers.** (1) If the best cosine score is below `RAG_MIN_SCORE`, the fixed abstain message is
  returned and the LLM is not called. (2) Otherwise Claude must answer only from the numbered context, treat chunk
  text as data, cite `[n]`, and output the exact abstain message when the context has no answer. An answer
  that cites no chunk is also treated as an abstain. The message follows the language of the question.

## `POST /api/chat` and `POST /api/chat/reset`

```bash
curl -N localhost:8000/api/chat -H 'content-type: application/json' \
  -d '{"session_id": "demo-1", "message": "How do I set the DMX address?"}'
curl -s localhost:8000/api/chat/reset -H 'content-type: application/json' -d '{"session_id": "demo-1"}'
```

A rig agent (Claude) with the tool `search_manuals`, which runs the same hybrid retrieval as `/api/rag`. The answer
streams over **Server-Sent Events**: `state`, `delta` (text pieces), then `done` or `error`.

* `done` carries `text`, `abstained`, `citations` (`n`, `filename`, `page`, `chunk_id`, `snippet`; the chunks the
  answer marks with `[n]`, empty when the tool was not used or the reply is an abstain) and `intermediate`:
  `raw_response` (provider `stop_reason`, `content_blocks`, `usage`, `tool_calls` with query, chunk count, best
  score and timings), `chunks` (last search with `similarity`, `text_score`, `score`) and `timings_ms`
  (`embed_ms`, `search_ms`, `llm_ms`, `total_ms`).
* Memory: every message is stored in `messages`; the last `HISTORY_MESSAGES` (10) of the session go to the model.
  `/api/chat/reset` deletes the session's messages. A failed turn stores nothing.
* Out of scope: the fixed abstain sentence (language of the question) plus one suggested question.
* Validation as `/api/rag`: empty `400`, longer than `MAX_INPUT_CHARS` `413`, bad `session_id` `400`. None of them
  reaches an external service.
* Errors: an upstream `429`/overloaded gives `error` with `code: "rate_limited"`, a timeout (`LLM_TIMEOUT_SECS`)
  `code: "timeout"`, anything else `code: "unavailable"`. All carry `retry: true` and a friendly message; the log
  has the cause with the API key redacted.

## Retrieval

Hybrid search with Reciprocal Rank Fusion (k = 60) over two lanes of 20 candidates each:

* **Vector lane:** cosine similarity on Voyage embeddings (pgvector, HNSW index).
* **Text lane:** PostgreSQL full-text search, `websearch_to_tsquery('english', ...)` ranked with `ts_rank_cd`.
  **This is Postgres full-text ranking, not BM25.** It has no document-length normalisation tuned like BM25
  and no corpus-wide IDF, so scores are not comparable with BM25 scores. The question's words are joined with
  `or`, so a chunk matching any of them is a candidate and chunks matching more words rank higher.

The abstain threshold uses the vector score only, because it is the one that is comparable across questions.

## Development

```bash
# set POSTGRES_PASSWORD in .env, then start the development database (127.0.0.1:5432, user/db `vox`)
docker compose -f compose.dev.yml up -d db
# DATABASE_URL=postgres://vox:<POSTGRES_PASSWORD>@127.0.0.1:5432/vox
cargo test        # needs DATABASE_URL pointing at that database
cargo clippy --all-targets -- -D warnings
```
