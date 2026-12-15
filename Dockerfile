# syntax=docker/dockerfile:1
FROM rust:1-slim-bookworm AS chef
RUN apt-get update && apt-get install -y --no-install-recommends pkg-config libssl-dev cmake clang \
    && rm -rf /var/lib/apt/lists/* && cargo install cargo-chef --locked
WORKDIR /app

FROM node:22-slim AS web
WORKDIR /web
# .npmrc carries legacy-peer-deps=true (orb-ui lists livekit-client as a peer we do not use).
COPY web/package.json web/package-lock.json web/.npmrc ./
RUN npm ci
COPY web/ ./
RUN npm run build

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
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates poppler-utils curl \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --system --uid 10001 --create-home voxforte
WORKDIR /app
COPY --from=builder /app/target/release/voxforte /usr/local/bin/voxforte
COPY --from=web /web/dist /app/web/dist
COPY data/manuals /app/data/manuals
ENV PORT=8000 MANUALS_DIR=/app/data/manuals MODELS_DIR=/app/models RUST_LOG=info
USER voxforte
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT}/health" > /dev/null || exit 1
CMD ["voxforte"]
