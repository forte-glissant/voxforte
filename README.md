# VoxForte

Chat, document Q&A (RAG) and speech assistant over a library of technical device manuals.
One Rust binary (axum + rig), PostgreSQL with pgvector, Claude for answers, Voyage for embeddings,
whisper.cpp for speech-to-text and Piper for text-to-speech.

## Dataset

Ten Clay Paky lighting-fixture manuals (PDF) in `data/manuals` (about 45 MB; multilingual, English included):
ALPHA SPOT HPE 575, ALPHA WASH 300, ALPHA WASH 1200, ALPHA BEAM 300, ALPHA BEAM 700, A.LEDA B-EYE K10/K20,
A.LEDA WASH K5/K10/K20 (two editions), STAGE PROFILE PLUS SV/AE and SUPERSHARPY. Because manuals share much of
their wording, every chunk starts with `[Product: <name> | ID: <id>]` before it is embedded.

## Architecture

```
browser (React, served by axum)
   |  /api/chat (SSE)    /api/rag    /api/speech
   v
axum ── rig agent (Claude) ── tool search_manuals ── hybrid retrieval ── PostgreSQL + pgvector
   |                                                    (Voyage embeddings)
   └── speech: Whisper (whisper-rs) -> same agent -> Piper
```

One container holds the binary, the web UI, the speech models and the dataset; PostgreSQL runs next to it.
Migrations run when the app connects, and the dataset is indexed automatically when the index is empty.

## Run

Needs Docker with Compose (linux/amd64) and two API keys (Anthropic, Voyage).

```bash
cp .env.example .env            # fill in ANTHROPIC_API_KEY and VOYAGE_API_KEY
docker compose up -d            # app + pgvector database
curl localhost:8000/health
```

Open <http://localhost:8000>. The first start indexes the manuals (about 80 s); `/health` shows
`index.ready: true` when RAG is usable. Re-index by hand:
`docker compose exec app voxforte ingest [--force]`.

To build the image yourself: `docker build --platform linux/amd64 -t forteglissant/voxforte:1.0.0 .`
(`data/manuals` must hold the PDFs).

**Port.** The app listens on 8000. To publish another host port, change the left number in `compose.yml`
(`"9000:8000"`). `PORT` changes the port inside the container; change the right number to match.

## Test

* Health: `curl localhost:8000/health` (the image's `HEALTHCHECK` runs `voxforte healthcheck`).
* Golden set: `scripts/run_tests.sh` sends the 20 rows of `tests/golden.jsonl` to a running app
  (`BASE_URL`, default `http://127.0.0.1:8000`) and prints pass/fail per row; needs `curl` and `jq`.
* Unit and integration tests: see Development.

## Limitations

* "Hybrid" search is vector similarity plus **PostgreSQL full-text ranking, not BM25** (see Retrieval).
* The answer model can occasionally cite the less specific of two similar pages (for example the two
  reset functions of a fixture).
* Speech is CPU only and takes about 6 to 10 s per turn; product names can be misheard.
* Only the manuals listed above are covered; the app abstains on anything else.
* The API has no authentication, only a per-IP rate limit. Do not expose it to the internet as is.

## Configuration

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
| `PORT` | `8000` | port the app listens on |
| `RATE_LIMIT_PER_MINUTE` | `10` | requests per IP per minute on the API |
| `INGEST_ON_START` | `true` | index the manuals at start when the index is empty |
| `MANUALS_DIR` | `data/manuals` | dataset folder |
| `LLM_TIMEOUT_SECS` | `60` | hard limit for one model turn |
| `STT_NO_SPEECH_MAX` | `0.6` | speech: above this no-speech probability the user is asked to repeat |
| `STT_MIN_AVG_LOGPROB` | `-1.0` | speech: below this average token log-probability the user is asked to repeat |
| `MODELS_DIR` | `models` | Whisper model, Piper voices and the Piper binary (read-only at runtime; baked into the image at `/app/models`) |
| `CACHE_DIR` | `<MODELS_DIR>/cache` | writable scratch for derived files (patched voice configs); `/data/cache` in the image |
| `WHISPER_LANGUAGE` | `auto` | language of the speech-to-text; `auto` detects it |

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

## Speech: `POST /api/speech`

Speech runs the same Chat agent (with `search_manuals`) between speech-to-text and text-to-speech:
WAV in, Whisper (`whisper-rs`, `ggml-base-q5_1.bin`, multilingual, language auto-detected), agent, Piper, WAV out. CPU only.

```bash
curl -s localhost:8000/api/speech -F audio=@question.wav -F session_id=demo-1
```

* **Input:** multipart form, field `audio` = WAV **PCM 16-bit, 16 kHz, mono** (the browser records and converts, so
  the image has no ffmpeg). Optional field `session_id` (conversation memory shared with Chat; a private one is
  created when absent). Anything else is refused, never converted:
  `415 unsupported_audio` (other rate/channels/bit depth, not a WAV), `400 empty_audio` (no bytes or 0 s),
  `400 audio_too_short` (< 0.3 s), `413 audio_too_long` (> 30 s, or an oversized upload), `400 missing_audio`.
* **Ask to repeat:** an empty transcript, `no_speech_prob > STT_NO_SPEECH_MAX` or average token log-probability
  `< STT_MIN_AVG_LOGPROB` returns `200 {"status": "retry", "retry": true, "message", "intermediate"}` and the LLM is
  not called. Silence is stopped earlier by an energy gate, before Whisper runs.
* **Answer:** `200 {"status": "ok", "transcript", "reply_text", "audio_base64" (WAV), "audio_mime", "language",
  "citations", "intermediate": {"transcript", "no_speech_prob", "avg_logprob", "tool_calls", "citations", "chunks"},
  "timings_ms": {"stt", "llm", "tts", "total"}}`. If Piper fails, `audio_base64` is `null` and the text is still
  returned. LLM errors map to `429` / `504` / `503` with a friendly message.
* **Voices:** the reply is spoken with the voice of its language: `en_US-lessac-medium` for English and
  `id_ID-news_tts-medium` for Indonesian (an English voice reading Indonesian text is unintelligible).
* Whisper and Piper run on blocking threads (`spawn_blocking`) behind a small semaphore. Logs hold sizes, durations,
  counts and the two scores, never audio or transcript text.
* `POST /api/speech/stream?session_id=...` takes the raw WAV body and streams the same turn over SSE
  (`transcript`, `delta`, `done`), for UIs that show text while it is written.

### Models: `scripts/fetch_models.sh`

The image ships the models in `/app/models` (owned by uid 10001, read-only at runtime), so no host mount is needed.
The only writable path is the `/data` volume (`voxdata` in `compose.yml`), where the engine puts derived files
(`CACHE_DIR=/data/cache`). The container runs with `--read-only --tmpfs /tmp -v voxdata:/data`. For local
development the app downloads missing models at start. The script downloads and **verifies size and SHA-256** of: `ggml-base-q5_1.bin` (whisper.cpp,
Hugging Face `ggerganov/whisper.cpp`), the two voices (`rhasspy/piper-voices`: `.onnx` + `.onnx.json`) and the
Piper binary. `scripts/fetch_models.sh --check` only verifies.

**Piper binary.** The standalone Linux x86_64 release `rhasspy/piper` **2023.11.14-2**
(`piper_linux_x86_64.tar.gz`, 26.5 MB) is still available. Its successor `OHF-Voice/piper1-gpl` (v1.9.x) ships
only Python wheels (about 34.8 MB, needs a Python runtime), so it is larger and adds an interpreter to the image.
The script keeps the standalone tarball and removes what speech does not use (the Arabic diacritics model
`libtashkeel_model.ort`, the `piper_phonemize` CLI and pkg-config files): 52 MB to 41 MB unpacked, checked
with a real synthesis. `KEEP_FULL_PIPER=1` keeps everything. The upstream repository is archived, so the release
will not change; the pinned checksum guards against a swapped file.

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
