//! HTTP API: /health, /api/modes, /api/chat (SSE), /api/reset, and the static UI.

use crate::agent::{Answer, Brain, Failure, Mode, classify_failure};
use crate::config::Config;
use crate::lang::{self, Lang};
use crate::rag::store;
use crate::ratelimit::RateLimiter;
use crate::speech::{Heard, SpeechEngine, SpeechError};
use axum::{
    Json, Router,
    extract::{ConnectInfo, Request, State},
    http::{HeaderMap, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response, Sse, sse::Event},
    routing::{get, post},
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sqlx::PgPool;
use std::{
    convert::Infallible,
    net::SocketAddr,
    sync::Arc,
    time::{Duration, Instant},
};
use tokio_stream::wrappers::ReceiverStream;
use tower_http::{
    compression::CompressionLayer,
    services::{ServeDir, ServeFile},
    trace::TraceLayer,
};

#[derive(Clone)]
pub struct AppState {
    pub cfg: Arc<Config>,
    pub pool: Option<PgPool>,
    pub brain: Option<Brain>,
    pub limiter: Arc<RateLimiter>,
    /// Filled once the speech models are loaded (they may download on first start).
    pub speech: Arc<std::sync::OnceLock<Arc<SpeechEngine>>>,
}

impl AppState {
    pub fn new(cfg: Config, pool: Option<PgPool>, brain: Option<Brain>) -> Self {
        let limiter = Arc::new(RateLimiter::new(
            cfg.rate_limit_per_minute,
            Duration::from_secs(60),
        ));
        Self {
            cfg: Arc::new(cfg),
            pool,
            brain,
            limiter,
            speech: Arc::new(std::sync::OnceLock::new()),
        }
    }

    fn mode_available(&self, mode: Mode) -> Result<(), &'static str> {
        match mode {
            Mode::Chat | Mode::Rag => {
                if self.pool.is_none() {
                    Err("database")
                } else if self.brain.is_none() {
                    Err("ANTHROPIC_API_KEY / VOYAGE_API_KEY")
                } else {
                    Ok(())
                }
            }
            Mode::Speech => {
                if self.pool.is_none() || self.brain.is_none() {
                    Err("ANTHROPIC_API_KEY / VOYAGE_API_KEY / database")
                } else if self.speech.get().is_none() {
                    Err("speech models (still loading or missing)")
                } else {
                    Ok(())
                }
            }
        }
    }
}

pub fn build_router(state: AppState) -> Router {
    let api = Router::new()
        .route("/api/modes", get(modes))
        .route("/api/chat", post(chat))
        .route("/api/rag", post(rag))
        .route("/api/reset", post(reset))
        .route("/api/chat/reset", post(reset))
        .route(
            "/api/speech",
            post(speech).layer(axum::extract::DefaultBodyLimit::max(12 * 1024 * 1024)),
        )
        .layer(middleware::from_fn_with_state(state.clone(), rate_limit));

    let web_dir = std::env::var("WEB_DIR").unwrap_or_else(|_| "web/dist".into());
    let mut app = Router::new()
        .route("/health", get(health))
        .merge(api)
        .with_state(state);
    if std::path::Path::new(&web_dir).is_dir() {
        let index = ServeFile::new(format!("{web_dir}/index.html"));
        app = app.fallback_service(ServeDir::new(&web_dir).fallback(index));
    }
    app.layer(CompressionLayer::new())
        .layer(TraceLayer::new_for_http())
}

fn client_key(headers: &HeaderMap, peer: Option<SocketAddr>) -> String {
    for h in ["cf-connecting-ip", "x-forwarded-for"] {
        if let Some(first) = headers
            .get(h)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.split(',').next())
        {
            return first.trim().to_string();
        }
    }
    peer.map(|p| p.ip().to_string())
        .unwrap_or_else(|| "unknown".into())
}

async fn rate_limit(State(st): State<AppState>, req: Request, next: Next) -> Response {
    let peer = req
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|c| c.0);
    let key = client_key(req.headers(), peer);
    if !st.limiter.check(&key) {
        return friendly(
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limited",
            "Too many requests. Please wait a moment and try again.",
        );
    }
    next.run(req).await
}

fn friendly(status: StatusCode, code: &str, message: &str) -> Response {
    (status, Json(json!({"error": code, "message": message}))).into_response()
}

async fn health(State(st): State<AppState>) -> Response {
    let db_ok = match &st.pool {
        Some(p) => sqlx::query("SELECT 1").execute(p).await.is_ok(),
        None => false,
    };
    let counts = match (&st.pool, db_ok) {
        (Some(p), true) => store::counts(p).await.ok(),
        _ => None,
    };
    let index_ready = counts.is_some_and(|c| c.chunks > 0);
    let mode = |m: Mode| st.mode_available(m).is_ok() && (m == Mode::Speech || db_ok);
    let body = json!({
        "status": if db_ok { if st.cfg.missing_env().is_empty() { "ok" } else { "degraded" } } else { "unavailable" },
        "database": db_ok,
        "index": {"ready": index_ready, "documents": counts.map(|c| c.documents), "chunks": counts.map(|c| c.chunks)},
        "modes": {"chat": mode(Mode::Chat), "rag": mode(Mode::Rag) && index_ready, "speech": mode(Mode::Speech)},
        "missing_env": st.cfg.missing_env(),
    });
    (
        if db_ok {
            StatusCode::OK
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        },
        Json(body),
    )
        .into_response()
}

async fn modes(State(st): State<AppState>) -> Json<serde_json::Value> {
    let m = |mode| match st.mode_available(mode) {
        Ok(()) => json!({"available": true}),
        Err(why) => json!({"available": false, "reason": format!("Missing: {why}")}),
    };
    Json(json!({"chat": m(Mode::Chat), "rag": m(Mode::Rag), "speech": m(Mode::Speech)}))
}

#[derive(Deserialize)]
pub struct ChatReq {
    pub session_id: String,
    /// Defaults to `chat`; the body `{"session_id", "message"}` is enough.
    #[serde(default)]
    pub mode: Mode,
    pub message: String,
}

#[derive(Serialize)]
struct DonePayload<'a> {
    #[serde(flatten)]
    answer: &'a Answer,
    lang: &'static str,
    intermediate: Intermediate<'a>,
}

/// What the process panel shows for a chat turn.
#[derive(Serialize)]
struct Intermediate<'a> {
    /// Content blocks, stop reason, usage and tool calls of the model run.
    raw_response: &'a Option<serde_json::Value>,
    /// Every chunk retrieved by the last search, with its scores.
    chunks: &'a [crate::rag::retrieve::Hit],
    timings_ms: &'a crate::agent::Timings,
}

impl<'a> DonePayload<'a> {
    fn new(answer: &'a Answer, lang: &'static str) -> Self {
        Self {
            answer,
            lang,
            intermediate: Intermediate {
                raw_response: &answer.raw_response,
                chunks: &answer.retrieved,
                timings_ms: &answer.timings,
            },
        }
    }
}

pub fn valid_session(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

async fn chat(
    State(st): State<AppState>,
    payload: Result<Json<ChatReq>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(p) => p,
        Err(_) => {
            return friendly(
                StatusCode::BAD_REQUEST,
                "bad_request",
                "The request was not valid.",
            );
        }
    };
    let message = req.message.trim().to_string();
    let lang = lang::detect(&message);
    if !valid_session(&req.session_id) {
        return friendly(StatusCode::BAD_REQUEST, "bad_session", "Invalid session.");
    }
    if message.is_empty() {
        return friendly(
            StatusCode::BAD_REQUEST,
            "empty_input",
            lang::empty_input(lang),
        );
    }
    if message.chars().count() > st.cfg.max_input_chars {
        return friendly(
            StatusCode::PAYLOAD_TOO_LARGE,
            "too_long",
            &lang::too_long(lang, st.cfg.max_input_chars),
        );
    }
    if let Err(why) = st.mode_available(req.mode) {
        return friendly(
            StatusCode::SERVICE_UNAVAILABLE,
            "mode_unavailable",
            &format!("This mode is unavailable right now (missing: {why})."),
        );
    }
    let (Some(pool), Some(brain)) = (st.pool.clone(), st.brain.clone()) else {
        return friendly(
            StatusCode::SERVICE_UNAVAILABLE,
            "mode_unavailable",
            "This mode is unavailable right now.",
        );
    };

    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(64);
    let history_n = st.cfg.history_messages;
    let timeout = std::time::Duration::from_secs(st.cfg.llm_timeout_secs);
    tokio::spawn(async move {
        let sse = Sse_(tx);
        sse.send("state", json!({"state": "thinking"})).await;
        let turn = Turn {
            pool,
            brain,
            history_n,
            timeout,
            session: req.session_id.clone(),
        };
        if let Some(answer) = turn.run(&sse, req.mode, &message, lang).await {
            let l = lang_code(lang);
            sse.send(
                "done",
                serde_json::to_value(DonePayload::new(&answer, l)).unwrap(),
            )
            .await;
        }
    });
    sse_response(rx)
}

fn lang_code(l: Lang) -> &'static str {
    if l == Lang::Id { "id" } else { "en" }
}

fn sse_response(rx: tokio::sync::mpsc::Receiver<Result<Event, Infallible>>) -> Response {
    Sse::new(ReceiverStream::new(rx))
        .keep_alive(axum::response::sse::KeepAlive::default())
        .into_response()
}

/// Sender of SSE events.
#[allow(non_camel_case_types)]
struct Sse_(tokio::sync::mpsc::Sender<Result<Event, Infallible>>);

impl Sse_ {
    async fn send(&self, name: &str, data: serde_json::Value) {
        let _ = self
            .0
            .send(Ok(Event::default().event(name).data(data.to_string())))
            .await;
    }
}

/// One agent turn shared by chat and speech: history in, streamed deltas out, memory saved.
struct Turn {
    pool: PgPool,
    brain: Brain,
    history_n: i64,
    timeout: std::time::Duration,
    session: String,
}

impl Turn {
    /// Streams `delta` events; on failure sends a friendly `error` event and returns None.
    /// Timeouts and 429/overloaded responses get their own message and a retry hint.
    async fn run(&self, sse: &Sse_, mode: Mode, message: &str, lang: Lang) -> Option<Answer> {
        let started = Instant::now();
        let history = store::recent_messages(&self.pool, &self.session, self.history_n)
            .await
            .unwrap_or_default();
        let (dtx, mut drx) = tokio::sync::mpsc::unbounded_channel::<String>();
        let b = self.brain.clone();
        let m = message.to_string();
        let work =
            tokio::spawn(async move { b.respond(mode, &m, &history, lang, Some(dtx)).await });
        let abort = work.abort_handle();
        let outcome = tokio::time::timeout(self.timeout, async {
            while let Some(d) = drx.recv().await {
                sse.send("delta", json!({"text": d})).await;
            }
            work.await
        })
        .await;
        let failure = match outcome {
            Ok(Ok(Ok(answer))) => {
                tracing::info!(
                    event = "answer_generated", mode = ?mode, abstained = answer.abstained,
                    retrieved = answer.retrieved.len(), citations = answer.citations.len(),
                    llm_ms = answer.timings.llm_ms, duration_ms = started.elapsed().as_millis() as u64,
                    "answer_generated"
                );
                let _ = store::save_message(&self.pool, &self.session, "user", message).await;
                let _ =
                    store::save_message(&self.pool, &self.session, "assistant", &answer.text).await;
                return Some(answer);
            }
            Ok(Ok(Err(e))) => {
                let text = self.brain.redact(&format!("{e:#}"));
                let kind = classify_failure(&text);
                tracing::error!(failure = kind.code(), error = %text, "turn failed");
                kind
            }
            Ok(Err(join)) => {
                tracing::error!(error = %join, "turn task failed");
                Failure::Unavailable
            }
            Err(_) => {
                abort.abort();
                tracing::error!(
                    failure = "timeout",
                    limit_secs = self.timeout.as_secs(),
                    "turn timed out"
                );
                Failure::Timeout
            }
        };
        sse.send(
            "error",
            json!({"message": failure.message(lang), "code": failure.code(), "retry": true}),
        )
        .await;
        None
    }
}

#[derive(Deserialize)]
struct RagReq {
    question: String,
}

/// `POST /api/rag {"question": "..."}`: grounded answer with citations and the intermediate pipeline output.
async fn rag(
    State(st): State<AppState>,
    payload: Result<Json<RagReq>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Ok(Json(req)) = payload else {
        return friendly(
            StatusCode::BAD_REQUEST,
            "bad_request",
            "The request must be JSON like {\"question\": \"...\"}.",
        );
    };
    // Validation first: invalid input never reaches Voyage, Claude or the database.
    let question = req.question.trim().to_string();
    let l = lang::detect(&question);
    if question.is_empty() {
        return friendly(StatusCode::BAD_REQUEST, "empty_input", lang::empty_input(l));
    }
    let max = st.cfg.max_input_chars;
    if question.chars().count() > max {
        return friendly(
            StatusCode::PAYLOAD_TOO_LARGE,
            "too_long",
            &lang::too_long(l, max),
        );
    }
    if let Err(why) = st.mode_available(Mode::Rag) {
        return friendly(
            StatusCode::SERVICE_UNAVAILABLE,
            "mode_unavailable",
            &format!("This mode is unavailable right now (missing: {why})."),
        );
    }
    let (Some(pool), Some(brain)) = (st.pool.as_ref(), st.brain.as_ref()) else {
        return friendly(
            StatusCode::SERVICE_UNAVAILABLE,
            "mode_unavailable",
            "This mode is unavailable right now.",
        );
    };
    match store::counts(pool).await {
        Ok(c) if c.chunks > 0 => {}
        Ok(_) => {
            return friendly(
                StatusCode::SERVICE_UNAVAILABLE,
                "index_not_ready",
                "The document index is not ready yet. Please try again in a moment.",
            );
        }
        Err(_) => {
            return friendly(
                StatusCode::SERVICE_UNAVAILABLE,
                "db_error",
                lang::unavailable(l),
            );
        }
    }
    match brain.rag(&question, l).await {
        Ok(resp) => Json(resp).into_response(),
        Err(e) => {
            tracing::error!(error = %e, "rag request failed");
            friendly(
                StatusCode::BAD_GATEWAY,
                "upstream_error",
                lang::unavailable(l),
            )
        }
    }
}

#[derive(Deserialize)]
struct SpeechQuery {
    session_id: String,
}

/// Language of a spoken question: Whisper's detection first, text heuristic as backup.
fn spoken_lang(t: &crate::speech::stt::Transcript) -> Lang {
    match t.language.as_deref() {
        Some("id") | Some("ms") => Lang::Id,
        _ => lang::detect(&t.text),
    }
}

async fn speech(
    State(st): State<AppState>,
    axum::extract::Query(q): axum::extract::Query<SpeechQuery>,
    body: axum::body::Bytes,
) -> Response {
    if !valid_session(&q.session_id) {
        return friendly(StatusCode::BAD_REQUEST, "bad_session", "Invalid session.");
    }
    if let Err(why) = st.mode_available(Mode::Speech) {
        return friendly(
            StatusCode::SERVICE_UNAVAILABLE,
            "mode_unavailable",
            &format!("This mode is unavailable right now (missing: {why})."),
        );
    }
    let (Some(pool), Some(brain), Some(engine)) =
        (st.pool.clone(), st.brain.clone(), st.speech.get().cloned())
    else {
        return friendly(
            StatusCode::SERVICE_UNAVAILABLE,
            "mode_unavailable",
            "This mode is unavailable right now.",
        );
    };
    let history_n = st.cfg.history_messages;
    let timeout = std::time::Duration::from_secs(st.cfg.llm_timeout_secs);
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(64);
    tokio::spawn(async move {
        let sse = Sse_(tx);
        let total = Instant::now();
        sse.send("state", json!({"state": "transcribing"})).await;
        let t0 = Instant::now();
        // Log sizes and durations only; never audio content or transcripts.
        let heard = engine.listen(body.to_vec()).await;
        let stt_ms = t0.elapsed().as_millis() as u64;
        tracing::info!(
            stage = "stt",
            bytes = body.len(),
            ms = stt_ms,
            "stt finished"
        );
        let transcript = match heard {
            Ok(Heard::Speech(t)) => t,
            Ok(Heard::Silent) => {
                let msg = crate::speech::silent_message(Lang::En);
                sse.send(
                    "unclear",
                    json!({"reason": "silent", "message": msg, "transcript": ""}),
                )
                .await;
                return;
            }
            Ok(Heard::Unclear(t)) => {
                let l = spoken_lang(&t);
                sse.send(
                    "unclear",
                    json!({
                        "reason": "unclear",
                        "message": crate::speech::unclear_message(l),
                        "transcript": t.text,
                    }),
                )
                .await;
                return;
            }
            Err(SpeechError::Invalid(m)) => {
                sse.send("error", json!({"message": m})).await;
                return;
            }
            Err(e) => {
                tracing::error!(error = %e, "speech failed");
                sse.send("error", json!({"message": lang::unavailable(Lang::En)}))
                    .await;
                return;
            }
        };
        let lang = spoken_lang(&transcript);
        sse.send(
            "transcript",
            json!({"text": transcript.text, "language": lang_code(lang)}),
        )
        .await;
        sse.send("state", json!({"state": "thinking"})).await;
        let turn = Turn {
            pool,
            brain,
            history_n,
            timeout,
            session: q.session_id,
        };
        let t1 = Instant::now();
        let Some(answer) = turn.run(&sse, Mode::Speech, &transcript.text, lang).await else {
            return;
        };
        let llm_ms = t1.elapsed().as_millis() as u64;
        sse.send("state", json!({"state": "speaking"})).await;
        let t2 = Instant::now();
        let audio = match engine.speak(&answer.text).await {
            Ok(wav) => Some(wav),
            Err(e) => {
                tracing::error!(error = %e, "tts failed");
                None // the text answer is still delivered
            }
        };
        let tts_ms = t2.elapsed().as_millis() as u64;
        tracing::info!(
            stage = "tts",
            ms = tts_ms,
            bytes = audio.as_ref().map(|a| a.len()),
            "tts finished"
        );
        let timings = json!({"stt_ms": stt_ms, "llm_ms": llm_ms, "tts_ms": tts_ms, "total_ms": total.elapsed().as_millis() as u64});
        tracing::info!(stage = "speech_total", ?timings, "speech turn complete");
        let mut done = serde_json::to_value(DonePayload::new(&answer, lang_code(lang))).unwrap();
        done["transcript"] = json!(transcript.text);
        done["timings"] = timings;
        done["audio_wav_base64"] = match audio {
            Some(wav) => {
                use base64::Engine as _;
                json!(base64::engine::general_purpose::STANDARD.encode(wav))
            }
            None => serde_json::Value::Null,
        };
        sse.send("done", done).await;
    });
    sse_response(rx)
}

#[derive(Deserialize)]
struct ResetReq {
    session_id: String,
}

async fn reset(State(st): State<AppState>, Json(req): Json<ResetReq>) -> Response {
    if !valid_session(&req.session_id) {
        return friendly(StatusCode::BAD_REQUEST, "bad_session", "Invalid session.");
    }
    if let Some(pool) = &st.pool
        && store::clear_session(pool, &req.session_id).await.is_err()
    {
        return friendly(
            StatusCode::SERVICE_UNAVAILABLE,
            "db_error",
            "Could not reset the conversation.",
        );
    }
    Json(json!({"ok": true})).into_response()
}
