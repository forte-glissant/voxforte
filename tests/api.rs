//! End-to-end API tests with mock Voyage + mock Anthropic servers and a real Postgres.
//! Needs Postgres + pgvector (see compose.dev.yml): DATABASE_URL=postgres://<user>:<password>@127.0.0.1:55433/<db> cargo test

use axum::{
    Json, Router, body::Bytes, extract::State, http::header, response::IntoResponse, routing::post,
};
use serde_json::{Value, json};
use sqlx::PgPool;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};
use voxforte::{
    agent::Brain,
    config::Config,
    lang,
    rag::{
        chunk::NewChunk,
        retrieve::Retriever,
        store,
        voyage::{DIM, Voyage},
    },
    routes::{AppState, build_router},
    speech::{
        SpeechEngine,
        audio::tests_support,
        stt::{SttEngine, Transcript},
        tts::TtsEngine,
    },
};

fn onehot(i: usize) -> Vec<f32> {
    let mut v = vec![0.0; DIM];
    v[i] = 1.0;
    v
}

async fn serve(app: Router) -> String {
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(
            l,
            app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
        )
        .await
        .unwrap()
    });
    format!("http://{addr}")
}

/// Voyage mock: every query/document gets onehot(0).
async fn mock_voyage() -> String {
    async fn h(Json(b): Json<Value>) -> Json<Value> {
        let n = b["input"].as_array().unwrap().len();
        Json(
            json!({"data": (0..n).map(|i| json!({"index": i, "embedding": onehot(0)})).collect::<Vec<_>>()}),
        )
    }
    serve(Router::new().route("/embeddings", post(h))).await
}

#[derive(Clone, Default)]
struct Llm {
    calls: Arc<AtomicUsize>,
    last_body: Arc<Mutex<Value>>,
    /// Final text the model answers with.
    reply: Arc<Mutex<String>>,
    /// Whether the model calls search_manuals first.
    use_tool: Arc<Mutex<bool>>,
}

fn sse(events: Vec<(&str, Value)>) -> impl IntoResponse {
    let body: String = events
        .iter()
        .map(|(n, d)| format!("event: {n}\ndata: {d}\n\n"))
        .collect();
    ([(header::CONTENT_TYPE, "text/event-stream")], body)
}

fn start() -> (&'static str, Value) {
    (
        "message_start",
        json!({"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[],"stop_reason":null,"usage":{"input_tokens":1,"output_tokens":1}}}),
    )
}

async fn llm_handler(State(llm): State<Llm>, body: Bytes) -> impl IntoResponse {
    llm.calls.fetch_add(1, Ordering::SeqCst);
    let v: Value = serde_json::from_slice(&body).unwrap();
    *llm.last_body.lock().unwrap() = v.clone();
    let has_tool_result = body.windows(11).any(|w| w == b"tool_result");
    if *llm.use_tool.lock().unwrap() && !has_tool_result {
        return sse(vec![
            start(),
            ("content_block_start", json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"search_manuals","input":{}}})),
            ("content_block_delta", json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"query\": \"reset device\"}"}})),
            ("content_block_stop", json!({"type":"content_block_stop","index":0})),
            ("message_delta", json!({"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":5}})),
            ("message_stop", json!({"type":"message_stop"})),
        ]).into_response();
    }
    let reply = llm.reply.lock().unwrap().clone();
    let (a, b) = reply.split_at(reply.len() / 2);
    sse(vec![
        start(),
        ("content_block_start", json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}})),
        ("content_block_delta", json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":a}})),
        ("content_block_delta", json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":b}})),
        ("content_block_stop", json!({"type":"content_block_stop","index":0})),
        ("message_delta", json!({"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":5}})),
        ("message_stop", json!({"type":"message_stop"})),
    ]).into_response()
}

async fn mock_llm() -> (String, Llm) {
    let llm = Llm::default();
    let app = Router::new()
        .fallback(post(llm_handler))
        .with_state(llm.clone());
    (serve(app).await, llm)
}

fn cfg() -> Config {
    let mut c = Config::from_env();
    c.database_url = Some("x".into());
    c.anthropic_api_key = Some("test-key".into());
    c.voyage_api_key = Some("test-key".into());
    c.rate_limit_per_minute = 1000;
    c.max_input_chars = 200;
    c.min_similarity = 0.35;
    c
}

async fn seed(pool: &PgPool, emb: Vec<f32>) {
    let chunks = vec![NewChunk {
        page: 4,
        position: 0,
        content: "To reset the device hold the power button for ten seconds.".into(),
    }];
    store::replace_document(pool, "manual-a.pdf", "s", 10, &chunks, &[emb])
        .await
        .unwrap();
}

struct Harness {
    base: String,
    llm: Llm,
}

async fn harness(pool: PgPool, cfg: Config) -> Harness {
    harness_with_speech(pool, cfg, None).await
}

async fn harness_with_speech(pool: PgPool, cfg: Config, speech: Option<SpeechEngine>) -> Harness {
    let _ = tracing_subscriber::fmt().with_test_writer().try_init();
    let voyage = Voyage::new(&mock_voyage().await, "k", "voyage-3.5");
    let (llm_url, llm) = mock_llm().await;
    let brain = Brain {
        anthropic_key: "test-key".into(),
        anthropic_base_url: Some(llm_url),
        model: "claude-test".into(),
        retriever: Retriever {
            pool: pool.clone(),
            voyage,
            top_k: 5,
        },
        min_similarity: cfg.min_similarity,
    };
    let state = AppState::new(cfg, Some(pool), Some(brain));
    if let Some(e) = speech {
        assert!(state.speech.set(Arc::new(e)).is_ok());
    }
    let base = serve(build_router(state)).await;
    Harness { base, llm }
}

/// POST /api/chat and parse the SSE body into (event, data) pairs.
async fn chat(h: &Harness, session: &str, mode: &str, msg: &str) -> Vec<(String, Value)> {
    let r = reqwest::Client::new()
        .post(format!("{}/api/chat", h.base))
        .json(&json!({"session_id": session, "mode": mode, "message": msg}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    let text = r.text().await.unwrap();
    text.split("\n\n")
        .filter(|b| !b.trim().is_empty())
        .filter_map(|b| {
            let ev = b
                .lines()
                .find_map(|l| l.strip_prefix("event:"))?
                .trim()
                .to_string();
            let data = b.lines().find_map(|l| l.strip_prefix("data:"))?.trim();
            Some((ev, serde_json::from_str(data).unwrap_or(Value::Null)))
        })
        .collect()
}

fn done(events: &[(String, Value)]) -> &Value {
    &events
        .iter()
        .find(|(e, _)| e == "done")
        .unwrap_or_else(|| panic!("no done event: {events:?}"))
        .1
}

#[sqlx::test(migrations = "./migrations")]
async fn chat_calls_search_tool_streams_text_and_cites_sources(pool: PgPool) {
    seed(&pool, onehot(0)).await;
    let h = harness(pool, cfg()).await;
    *h.llm.use_tool.lock().unwrap() = true;
    *h.llm.reply.lock().unwrap() =
        "Hold the power button for ten seconds [manual-a.pdf page 4].".into();
    let ev = chat(&h, "s-1", "chat", "How do I reset the device?").await;
    assert_eq!(ev[0].0, "state");
    assert!(
        ev.iter().filter(|(e, _)| e == "delta").count() >= 2,
        "text must stream incrementally"
    );
    let d = done(&ev);
    assert_eq!(d["abstained"], false);
    assert_eq!(d["lang"], "en");
    assert_eq!(d["sources"][0]["file_name"], "manual-a.pdf");
    assert_eq!(d["sources"][0]["page"], 4);
    assert!(
        d["retrieved"][0]["similarity"].as_f64().unwrap() > 0.99,
        "chunks carry scores for the process panel"
    );
    assert!(d["raw_llm"].as_str().unwrap().contains("end_turn") || d["raw_llm"].is_string());
    assert!(d["text"].as_str().unwrap().contains("ten seconds"));
    assert_eq!(
        h.llm.calls.load(Ordering::SeqCst),
        2,
        "tool call turn + answer turn"
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn rag_out_of_scope_abstains_without_calling_llm_in_both_languages(pool: PgPool) {
    seed(&pool, onehot(5)).await; // orthogonal to the query embedding -> similarity 0
    let h = harness(pool, cfg()).await;
    let en = chat(
        &h,
        "s-2",
        "rag",
        "Who was the first president of Indonesia?",
    )
    .await;
    let d = done(&en);
    assert_eq!(d["abstained"], true);
    assert_eq!(d["text"], lang::ABSTAIN_EN);
    assert_eq!(
        d["sources"].as_array().unwrap().len(),
        0,
        "no false references on abstain"
    );
    assert_eq!(d["raw_llm"], Value::Null);
    let id = chat(
        &h,
        "s-2",
        "rag",
        "Siapa presiden pertama Indonesia? Tolong jawab ini.",
    )
    .await;
    assert_eq!(done(&id)["text"], lang::ABSTAIN_ID);
    assert_eq!(
        h.llm.calls.load(Ordering::SeqCst),
        0,
        "gate is enforced in code, before the LLM"
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn rag_answers_from_context_with_citation(pool: PgPool) {
    seed(&pool, onehot(0)).await;
    let h = harness(pool, cfg()).await;
    *h.llm.reply.lock().unwrap() =
        "Hold the power button for ten seconds [manual-a.pdf page 4].".into();
    let ev = chat(&h, "s-3", "rag", "What is the way to restore the device?").await;
    let d = done(&ev);
    assert_eq!(d["abstained"], false);
    assert_eq!(d["sources"][0]["page"], 4);
    let sent = h.llm.last_body.lock().unwrap().to_string();
    assert!(
        sent.contains("CONTEXT:") && sent.contains("ten seconds"),
        "retrieved context goes to the LLM"
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn chat_mode_abstain_clears_sources(pool: PgPool) {
    seed(&pool, onehot(0)).await;
    let h = harness(pool, cfg()).await;
    *h.llm.use_tool.lock().unwrap() = true;
    *h.llm.reply.lock().unwrap() = lang::ABSTAIN_EN.into();
    let ev = chat(&h, "s-4", "chat", "Write me a love poem").await;
    let d = done(&ev);
    assert_eq!(d["abstained"], true);
    assert_eq!(d["sources"].as_array().unwrap().len(), 0);
}

#[sqlx::test(migrations = "./migrations")]
async fn follow_up_uses_previous_messages_and_reset_clears_them(pool: PgPool) {
    seed(&pool, onehot(0)).await;
    let h = harness(pool, cfg()).await;
    *h.llm.reply.lock().unwrap() = "Hello! I can answer questions about the manuals.".into();
    chat(&h, "s-5", "chat", "Hello, what can you help me with?").await;
    chat(&h, "s-5", "chat", "And what about the next step?").await;
    let sent = h.llm.last_body.lock().unwrap().clone();
    let msgs = sent["messages"].as_array().unwrap();
    assert!(msgs.len() >= 3, "history + new message, got {}", msgs.len());
    assert!(sent.to_string().contains("what can you help me with"));

    let c = reqwest::Client::new();
    let r = c
        .post(format!("{}/api/reset", h.base))
        .json(&json!({"session_id": "s-5"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    chat(&h, "s-5", "chat", "Hi again").await;
    let after = h.llm.last_body.lock().unwrap().clone();
    assert_eq!(after["messages"].as_array().unwrap().len(), 1);
}

#[sqlx::test(migrations = "./migrations")]
async fn invalid_inputs_are_rejected_politely_without_calling_the_llm(pool: PgPool) {
    let h = harness(pool, cfg()).await;
    let c = reqwest::Client::new();
    let post = |body: Value| c.post(format!("{}/api/chat", h.base)).json(&body).send();
    let empty = post(json!({"session_id":"s","mode":"chat","message":"   \n "}))
        .await
        .unwrap();
    assert_eq!(empty.status(), 400);
    let b: Value = empty.json().await.unwrap();
    assert_eq!(b["error"], "empty_input");

    let long = post(json!({"session_id":"s","mode":"chat","message":"x".repeat(20_000)}))
        .await
        .unwrap();
    assert_eq!(long.status(), 400);
    assert_eq!(long.json::<Value>().await.unwrap()["error"], "too_long");

    let bad = c
        .post(format!("{}/api/chat", h.base))
        .body("{not json")
        .header("content-type", "application/json")
        .send()
        .await
        .unwrap();
    assert_eq!(bad.status(), 400);

    let sess = post(json!({"session_id":"../etc","mode":"chat","message":"hi"}))
        .await
        .unwrap();
    assert_eq!(sess.status(), 400);

    let speech = post(json!({"session_id":"s","mode":"speech","message":"hi"}))
        .await
        .unwrap();
    assert_eq!(speech.status(), 503);
    assert_eq!(h.llm.calls.load(Ordering::SeqCst), 0);
}

#[sqlx::test(migrations = "./migrations")]
async fn upstream_llm_failure_is_a_friendly_error_event(pool: PgPool) {
    seed(&pool, onehot(0)).await;
    let voyage = Voyage::new(&mock_voyage().await, "k", "voyage-3.5");
    let dead = "http://127.0.0.1:9".to_string(); // nothing listens here
    let brain = Brain {
        anthropic_key: "test-key".into(),
        anthropic_base_url: Some(dead),
        model: "m".into(),
        retriever: Retriever {
            pool: pool.clone(),
            voyage,
            top_k: 5,
        },
        min_similarity: 0.35,
    };
    let base = serve(build_router(AppState::new(cfg(), Some(pool), Some(brain)))).await;
    let h = Harness {
        base,
        llm: Llm::default(),
    };
    let ev = chat(&h, "s-6", "rag", "How do I reset the device?").await;
    let err = &ev
        .iter()
        .find(|(e, _)| e == "error")
        .expect("error event")
        .1;
    let msg = err["message"].as_str().unwrap();
    assert!(msg.contains("unavailable") && !msg.contains("127.0.0.1") && !msg.contains("panicked"));
}

#[sqlx::test(migrations = "./migrations")]
async fn health_reports_index_and_modes(pool: PgPool) {
    seed(&pool, onehot(0)).await;
    let h = harness(pool, cfg()).await;
    let r = reqwest::get(format!("{}/health", h.base)).await.unwrap();
    assert_eq!(r.status(), 200);
    let b: Value = r.json().await.unwrap();
    assert_eq!(b["database"], true);
    assert_eq!(b["index"]["chunks"], 1);
    assert_eq!(b["modes"]["chat"], true);
    assert_eq!(b["modes"]["speech"], false);
}

#[tokio::test]
async fn health_fails_without_database_and_modes_are_unavailable() {
    let mut c = cfg();
    c.anthropic_api_key = None;
    let base = serve(build_router(AppState::new(c, None, None))).await;
    let r = reqwest::get(format!("{base}/health")).await.unwrap();
    assert_eq!(r.status(), 503);
    let b: Value = r.json().await.unwrap();
    assert_eq!(b["status"], "unavailable");
    assert!(
        b["missing_env"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "ANTHROPIC_API_KEY")
    );
    let m: Value = reqwest::get(format!("{base}/api/modes"))
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(m["chat"]["available"], false);
}

#[tokio::test]
async fn rate_limit_returns_429_after_limit() {
    let mut c = cfg();
    c.rate_limit_per_minute = 3;
    let base = serve(build_router(AppState::new(c, None, None))).await;
    let client = reqwest::Client::new();
    let mut codes = vec![];
    for _ in 0..5 {
        codes.push(
            client
                .get(format!("{base}/api/modes"))
                .header("x-forwarded-for", "9.9.9.9")
                .send()
                .await
                .unwrap()
                .status()
                .as_u16(),
        );
    }
    assert_eq!(codes, vec![200, 200, 200, 429, 429]);
    let other = client
        .get(format!("{base}/api/modes"))
        .header("x-forwarded-for", "8.8.8.8")
        .send()
        .await
        .unwrap();
    assert_eq!(other.status(), 200);
}

// ---------------------------------------------------------------- speech

struct FakeStt {
    calls: Arc<AtomicUsize>,
    result: Transcript,
}
impl SttEngine for FakeStt {
    fn transcribe(&self, _s: &[f32]) -> anyhow::Result<Transcript> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(self.result.clone())
    }
}

struct FakeTts {
    fail: bool,
    spoken: Arc<Mutex<Vec<String>>>,
}
impl TtsEngine for FakeTts {
    fn synthesize(&self, text: &str) -> anyhow::Result<Vec<u8>> {
        self.spoken.lock().unwrap().push(text.to_string());
        anyhow::ensure!(!self.fail, "piper down");
        Ok(tests_support::noise_wav(0.5, 0.3)) // any valid WAV
    }
}

struct SpeechFixture {
    engine: SpeechEngine,
    stt_calls: Arc<AtomicUsize>,
    spoken: Arc<Mutex<Vec<String>>>,
}

fn speech_fixture(text: &str, lang: &str, no_speech: f32, tts_fails: bool) -> SpeechFixture {
    let stt_calls = Arc::new(AtomicUsize::new(0));
    let spoken = Arc::new(Mutex::new(vec![]));
    let stt = FakeStt {
        calls: stt_calls.clone(),
        result: Transcript {
            text: text.into(),
            language: Some(lang.into()),
            no_speech,
        },
    };
    let tts = FakeTts {
        fail: tts_fails,
        spoken: spoken.clone(),
    };
    SpeechFixture {
        engine: SpeechEngine::new(Arc::new(stt), Arc::new(tts), 1),
        stt_calls,
        spoken,
    }
}

async fn speak(h: &Harness, body: Vec<u8>) -> (u16, Vec<(String, Value)>) {
    let r = reqwest::Client::new()
        .post(format!("{}/api/speech?session_id=sp-1", h.base))
        .body(body)
        .send()
        .await
        .unwrap();
    let status = r.status().as_u16();
    let text = r.text().await.unwrap();
    let ev = text
        .split("\n\n")
        .filter(|b| !b.trim().is_empty())
        .filter_map(|b| {
            let ev = b
                .lines()
                .find_map(|l| l.strip_prefix("event:"))?
                .trim()
                .to_string();
            let data = b.lines().find_map(|l| l.strip_prefix("data:"))?.trim();
            Some((ev, serde_json::from_str(data).unwrap_or(Value::Null)))
        })
        .collect();
    (status, ev)
}

fn event<'a>(ev: &'a [(String, Value)], name: &str) -> Option<&'a Value> {
    ev.iter().find(|(e, _)| e == name).map(|(_, v)| v)
}

#[sqlx::test(migrations = "./migrations")]
async fn speech_turn_transcribes_answers_and_returns_audio(pool: PgPool) {
    seed(&pool, onehot(0)).await;
    let f = speech_fixture(
        "How do I reset the device to factory settings?",
        "en",
        0.01,
        false,
    );
    let (stt_calls, spoken) = (f.stt_calls.clone(), f.spoken.clone());
    let h = harness_with_speech(pool, cfg(), Some(f.engine)).await;
    *h.llm.use_tool.lock().unwrap() = true;
    *h.llm.reply.lock().unwrap() =
        "Hold the power button for ten seconds [manual-a.pdf page 4].".into();
    let (status, ev) = speak(&h, tests_support::noise_wav(2.0, 0.4)).await;
    assert_eq!(status, 200);
    let states: Vec<&str> = ev
        .iter()
        .filter(|(e, _)| e == "state")
        .map(|(_, v)| v["state"].as_str().unwrap())
        .collect();
    assert_eq!(states, vec!["transcribing", "thinking", "speaking"]);
    assert_eq!(
        event(&ev, "transcript").unwrap()["text"],
        "How do I reset the device to factory settings?"
    );
    let d = event(&ev, "done").expect("done");
    assert_eq!(
        d["transcript"],
        "How do I reset the device to factory settings?"
    );
    assert_eq!(d["sources"][0]["page"], 4);
    for k in ["stt_ms", "llm_ms", "tts_ms", "total_ms"] {
        assert!(d["timings"][k].is_u64(), "missing timing {k}");
    }
    use base64::Engine as _;
    let wav = base64::engine::general_purpose::STANDARD
        .decode(d["audio_wav_base64"].as_str().unwrap())
        .unwrap();
    assert_eq!(&wav[..4], b"RIFF");
    // the audio is generated from the reply text, with the citation removed
    assert_eq!(
        spoken.lock().unwrap()[0],
        "Hold the power button for ten seconds ."
    );
    assert_eq!(stt_calls.load(Ordering::SeqCst), 1);
    let sent = h.llm.last_body.lock().unwrap().to_string();
    assert!(
        sent.contains("read aloud"),
        "speech mode asks the model for short spoken answers"
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn unclear_audio_asks_to_repeat_without_calling_the_llm(pool: PgPool) {
    let f = speech_fixture("[BLANK_AUDIO]", "en", 0.2, false);
    let h = harness_with_speech(pool, cfg(), Some(f.engine)).await;
    let (status, ev) = speak(&h, tests_support::noise_wav(2.0, 0.4)).await;
    assert_eq!(status, 200);
    let u = event(&ev, "unclear").expect("unclear event");
    assert_eq!(u["reason"], "unclear");
    assert!(u["message"].as_str().unwrap().contains("repeat"));
    assert!(event(&ev, "done").is_none() && event(&ev, "delta").is_none());
    assert_eq!(h.llm.calls.load(Ordering::SeqCst), 0);
}

#[sqlx::test(migrations = "./migrations")]
async fn silent_or_invalid_audio_never_reaches_stt_or_llm(pool: PgPool) {
    let f = speech_fixture("anything at all", "en", 0.0, false);
    let stt_calls = f.stt_calls.clone();
    let h = harness_with_speech(pool, cfg(), Some(f.engine)).await;
    let (_, ev) = speak(&h, tests_support::silence_wav(2.0)).await;
    assert_eq!(event(&ev, "unclear").unwrap()["reason"], "silent");
    for bad in [
        vec![],
        b"not audio".to_vec(),
        tests_support::noise_wav(0.05, 0.4),
    ] {
        let (status, ev) = speak(&h, bad).await;
        assert_eq!(status, 200);
        let msg = event(&ev, "error").expect("friendly error")["message"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(!msg.contains("panicked") && !msg.contains("hound"), "{msg}");
    }
    assert_eq!(stt_calls.load(Ordering::SeqCst), 0);
    assert_eq!(h.llm.calls.load(Ordering::SeqCst), 0);
}

#[sqlx::test(migrations = "./migrations")]
async fn tts_failure_still_delivers_the_text_answer(pool: PgPool) {
    let f = speech_fixture(
        "Bagaimana cara mengatur ulang perangkat ini?",
        "id",
        0.01,
        true,
    );
    let h = harness_with_speech(pool, cfg(), Some(f.engine)).await;
    *h.llm.reply.lock().unwrap() = "Tahan tombol daya selama sepuluh detik.".into();
    let (_, ev) = speak(&h, tests_support::noise_wav(2.0, 0.4)).await;
    assert_eq!(event(&ev, "transcript").unwrap()["language"], "id");
    let d = event(&ev, "done").expect("done despite tts failure");
    assert_eq!(d["audio_wav_base64"], Value::Null);
    assert!(d["text"].as_str().unwrap().contains("sepuluh detik"));
}

#[sqlx::test(migrations = "./migrations")]
async fn speech_is_unavailable_until_models_are_loaded(pool: PgPool) {
    let h = harness(pool, cfg()).await;
    let (status, _) = speak(&h, tests_support::noise_wav(2.0, 0.4)).await;
    assert_eq!(status, 503);
    let m: Value = reqwest::get(format!("{}/api/modes", h.base))
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(m["speech"]["available"], false);
    assert_eq!(m["chat"]["available"], true, "other modes keep running");
}
