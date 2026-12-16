# VoxForte

Chat, document Q&A (RAG) and speech assistant over ten lighting-fixture manuals, in one `linux/amd64` image.
Rust (axum + rig), Claude for answers, Voyage embeddings, PostgreSQL + pgvector, Whisper speech-to-text and
Piper text-to-speech on CPU. Speech models and the dataset are inside the image.

Source: https://github.com/forte-glissant/voxforte

## Submission evidence

Full report (Indonesian), with every input, output, intermediate result and screenshot:
**[https://github.com/forte-glissant/voxforte/blob/master/docs/submission.md](https://github.com/forte-glissant/voxforte/blob/master/docs/submission.md)**

* Golden set: 20/20 passed on this image ([test-summary.txt](https://github.com/forte-glissant/voxforte/blob/master/docs/evidence/test-summary.txt), [responses](https://github.com/forte-glissant/voxforte/tree/master/docs/evidence/tests)). One speech question is intermittently answered with an abstain.
* Abstain / graceful failure: out-of-scope questions, unknown device, prompt injection, empty and over-long input, noisy audio.
* Fresh pull: [log](https://github.com/forte-glissant/voxforte/blob/master/docs/evidence/fresh-pull.txt), [pull on another machine](https://github.com/forte-glissant/voxforte/blob/master/docs/evidence/screens/docker-pull-windows.png).
* Screenshots: [Chat](https://github.com/forte-glissant/voxforte/blob/master/docs/evidence/screens/chat.png), [RAG](https://github.com/forte-glissant/voxforte/blob/master/docs/evidence/screens/rag.png), [Speech](https://github.com/forte-glissant/voxforte/blob/master/docs/evidence/screens/speech.png), [microphone](https://github.com/forte-glissant/voxforte/blob/master/docs/evidence/screens/uji-mikrofon.png).

## Quick start

You need Docker with Compose, an Anthropic API key and a Voyage API key.

Create a `.env` file:

```
ANTHROPIC_API_KEY=your-anthropic-api-key
VOYAGE_API_KEY=your-voyage-api-key
```

Create `compose.yml` next to it:

```yaml
services:
  db:
    image: pgvector/pgvector:pg17
    environment:
      POSTGRES_USER: voxforte
      POSTGRES_PASSWORD: voxforte
      POSTGRES_DB: voxforte
    volumes:
      - pgdata:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U voxforte -d voxforte"]
      interval: 5s
      timeout: 3s
      retries: 10
  app:
    image: forteglissant/voxforte:1.0.0
    depends_on:
      db:
        condition: service_healthy
    env_file: .env
    environment:
      DATABASE_URL: postgres://voxforte:voxforte@db:5432/voxforte
    ports:
      - "8000:8000"
    volumes:
      - voxdata:/data
volumes:
  pgdata:
  voxdata:
```

Start it:

```bash
docker compose up -d
curl localhost:8000/health
```

Open http://localhost:8000. The first start indexes the manuals (about 80 s); RAG is ready when `/health` shows
`"ready": true`. Microphone recording works on `localhost` or over HTTPS only.

## Modes

* **Chat**: an agent that searches the manuals and cites file and page.
* **RAG**: one question, one grounded answer with sources; it abstains when the manuals do not cover it.
* **Speech**: record a question, get the transcript, the answer and spoken audio (English or Indonesian).

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `ANTHROPIC_API_KEY` | - | required |
| `VOYAGE_API_KEY` | - | required |
| `DATABASE_URL` | set by compose | PostgreSQL with the `vector` extension |
| `ANTHROPIC_MODEL` | `claude-sonnet-5-5` | answer model |
| `RAG_TOP_K` | `5` | passages given to the model |
| `RAG_MIN_SCORE` | `0.49` | below this best similarity the app abstains |
| `RATE_LIMIT_PER_MINUTE` | `10` | requests per IP per minute |
| `PORT` | `8000` | port inside the container |

## Image

* Tags: `1.0.0`, `latest`. Platform: `linux/amd64`. Download size about 290 MB.
* Runs as a non-root user; the only writable path is the `/data` volume.
* Built-in `HEALTHCHECK` (`voxforte healthcheck`).
* No keys are stored in the image; they are read from the environment only.

## Limitations

* Hybrid search is vector similarity plus PostgreSQL full-text ranking, not BM25.
* Speech runs on CPU and takes about 6 to 10 s per turn; product names can be misheard.
* The API has no authentication, only a rate limit. Do not expose it to the internet as is.
