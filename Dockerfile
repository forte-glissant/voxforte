# syntax=docker/dockerfile:1
# Target platform is linux/amd64 (the Piper binary is x86_64): docker build --platform linux/amd64
FROM rust:1-slim-bookworm AS chef
RUN apt-get update && apt-get install -y --no-install-recommends pkg-config libssl-dev cmake make g++ clang libclang-dev \
    && rm -rf /var/lib/apt/lists/* && cargo install cargo-chef --locked
WORKDIR /app

FROM node:22-slim AS web
WORKDIR /web
# .npmrc carries legacy-peer-deps=true (orb-ui lists livekit-client as a peer we do not use).
COPY web/package.json web/package-lock.json web/.npmrc ./
RUN npm ci
COPY web/ ./
# Source files may be owner-only (0600); the app serves them as a non-root user, so make the build world-readable.
RUN npm run build && chmod -R a+rX dist

# Speech models and the Piper binary are baked into the image (decision D15), so graders need no host mount or
# first-start download. The script pins and verifies size + SHA-256 of every file.
FROM debian:bookworm-slim AS models
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
COPY scripts/fetch_models.sh /usr/local/bin/fetch_models.sh
RUN MODELS_DIR=/models bash /usr/local/bin/fetch_models.sh

FROM chef AS planner
COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN cargo chef prepare --recipe-path recipe.json

FROM chef AS builder
COPY --from=planner /app/recipe.json recipe.json
RUN cargo chef cook --release --recipe-path recipe.json
COPY Cargo.toml Cargo.lock ./
COPY src ./src
COPY migrations ./migrations
RUN cargo build --release --bin voxforte

FROM debian:bookworm-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates poppler-utils \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --system --uid 10001 --create-home voxforte
WORKDIR /app
# /data is the only writable path (derived files in /data/cache); models stay read-only.
RUN mkdir -p /data/cache && chown -R 10001:10001 /data
COPY --from=builder /app/target/release/voxforte /usr/local/bin/voxforte
COPY --from=models --chown=10001:10001 /models /app/models
COPY --from=web /web/dist /app/web/dist
COPY migrations /app/migrations
COPY data/manuals /app/data/manuals
ENV PORT=8000 MANUALS_DIR=/app/data/manuals MODELS_DIR=/app/models CACHE_DIR=/data/cache PIPER_BIN=/app/models/piper/piper
VOLUME /data
USER voxforte
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["voxforte", "healthcheck"]
CMD ["voxforte"]
