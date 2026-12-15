# syntax=docker/dockerfile:1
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
RUN npm run build

# Piper TTS standalone binary (ships its own libs + espeak-ng-data). Pin matches scripts/fetch_models.sh.
FROM debian:bookworm-slim AS piper
ARG PIPER_URL=https://github.com/rhasspy/piper/releases/download/2023.11.14-2/piper_linux_x86_64.tar.gz
ARG PIPER_SHA256=a50cb45f355b7af1f6d758c1b360717877ba0a398cc8cbe6d2a7a3a26e225992
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fL --retry 3 -o /tmp/piper.tgz "$PIPER_URL" \
    && echo "$PIPER_SHA256  /tmp/piper.tgz" | sha256sum -c - \
    && mkdir -p /opt && tar -xzf /tmp/piper.tgz -C /opt \
    && rm -rf /opt/piper/libtashkeel_model.ort /opt/piper/piper_phonemize /opt/piper/pkgconfig /tmp/piper.tgz

# Speech models are baked into the image (decision D15) so graders need no host mount or first-start download.
FROM debian:bookworm-slim AS models
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
COPY scripts/fetch_models.sh /usr/local/bin/fetch_models.sh
RUN MODELS_DIR=/models bash /usr/local/bin/fetch_models.sh --no-piper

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
# /data is the only writable path (derived files in /data/cache); models stay read-only.
RUN mkdir -p /data/cache && chown -R 10001:10001 /data
COPY --from=builder /app/target/release/voxforte /usr/local/bin/voxforte
COPY --from=piper /opt/piper /opt/piper
COPY --from=models --chown=10001:10001 /models /app/models
COPY --from=web /web/dist /app/web/dist
COPY data/manuals /app/data/manuals
ENV PORT=8000 MANUALS_DIR=/app/data/manuals MODELS_DIR=/app/models CACHE_DIR=/data/cache PIPER_BIN=/opt/piper/piper RUST_LOG=info
VOLUME /data
USER voxforte
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT}/health" > /dev/null || exit 1
CMD ["voxforte"]
