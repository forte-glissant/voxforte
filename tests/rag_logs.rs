//! The RAG endpoint logs `retrieval_done`, `answer_generated` and `abstain_triggered` with durations.
//! Own test binary: it installs a global tracing subscriber that captures JSON log lines.

use axum::{Json, Router, routing::post};
use serde_json::{Value, json};
use sqlx::PgPool;
use std::sync::{Arc, Mutex};
use voxforte::{
    agent::Brain,
    lang,
    rag::{
        chunk::NewChunk,
        retrieve::Retriever,
        store,
        voyage::{DIM, Voyage},
    },
};

#[derive(Clone, Default)]
struct Capture(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for Capture {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for Capture {
    type Writer = Capture;
    fn make_writer(&'a self) -> Capture {
        self.clone()
    }
}

fn onehot(i: usize) -> Vec<f32> {
    let mut v = vec![0.0; DIM];
    v[i] = 1.0;
    v
}

async fn serve(app: Router) -> String {
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    format!("http://{addr}")
}

fn events(cap: &Capture, name: &str) -> Vec<Value> {
    let text = String::from_utf8(cap.0.lock().unwrap().clone()).unwrap();
    text.lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter(|v| v["fields"]["event"] == name)
        .collect()
}

#[sqlx::test(migrations = "./migrations")]
async fn rag_logs_the_three_events_with_durations(pool: PgPool) {
    let cap = Capture::default();
    tracing::subscriber::set_global_default(
        tracing_subscriber::fmt()
            .json()
            .with_writer(cap.clone())
            .with_max_level(tracing::Level::INFO)
            .finish(),
    )
    .unwrap();

    let voyage_url = serve(Router::new().route(
        "/embeddings",
        post(|Json(b): Json<Value>| async move {
            let n = b["input"].as_array().unwrap().len();
            Json(json!({"data": (0..n).map(|i| json!({"index": i, "embedding": onehot(0)})).collect::<Vec<_>>()}))
        }),
    ))
    .await;
    let reply = Arc::new(Mutex::new(String::new()));
    let r2 = reply.clone();
    let llm_url = serve(Router::new().fallback(post(move |_: Json<Value>| {
        let text = r2.lock().unwrap().clone();
        async move {
            Json(json!({"id":"m","type":"message","role":"assistant","model":"m",
                "content":[{"type":"text","text":text}],"stop_reason":"end_turn","stop_sequence":null,
                "usage":{"input_tokens":3,"output_tokens":2}}))
        }
    })))
    .await;

    let chunk = NewChunk {
        page: 1,
        position: 0,
        content: "Hold the power button for ten seconds.".into(),
    };
    store::replace_document(&pool, "m.pdf", "s", 1, &[chunk], &[onehot(0)])
        .await
        .unwrap();
    let mut brain = Brain {
        anthropic_key: "k".into(),
        anthropic_base_url: Some(llm_url),
        model: "claude-test".into(),
        retriever: Retriever {
            pool: pool.clone(),
            voyage: Voyage::new(&voyage_url, "k", "voyage-3.5"),
            top_k: 5,
        },
        min_similarity: 0.49,
    };

    // 1) answered
    *reply.lock().unwrap() = "Hold the power button for ten seconds [1].".into();
    let ans = brain
        .rag("How do I reset it?", lang::Lang::En)
        .await
        .unwrap();
    assert!(!ans.abstained);
    assert_eq!(events(&cap, "retrieval_done").len(), 1);
    assert_eq!(events(&cap, "answer_generated").len(), 1);
    assert_eq!(events(&cap, "abstain_triggered").len(), 0);
    let done = &events(&cap, "answer_generated")[0]["fields"];
    assert!(done["duration_ms"].is_u64() && done["llm_ms"].is_u64());
    let ret = &events(&cap, "retrieval_done")[0]["fields"];
    assert!(ret["embed_ms"].is_u64() && ret["search_ms"].is_u64() && ret["chunks"] == 1);

    // 2) layer 2: the model abstains
    *reply.lock().unwrap() = lang::ABSTAIN_EN.into();
    assert!(
        brain
            .rag("What is the price?", lang::Lang::En)
            .await
            .unwrap()
            .abstained
    );
    let a = events(&cap, "abstain_triggered");
    assert_eq!(a.len(), 1);
    assert_eq!(a[0]["fields"]["reason"], "model_abstained");
    assert!(a[0]["fields"]["duration_ms"].is_u64());

    // 3) layer 1: score below the threshold, the LLM is not called
    brain.min_similarity = 1.5; // unreachable cosine
    assert!(
        brain
            .rag("Anything", lang::Lang::En)
            .await
            .unwrap()
            .abstained
    );
    let a = events(&cap, "abstain_triggered");
    assert_eq!(a.len(), 2);
    assert_eq!(a[1]["fields"]["reason"], "below_min_score");
    assert_eq!(events(&cap, "retrieval_done").len(), 3);

    // logs never contain secrets or the retrieved text
    let all = String::from_utf8(cap.0.lock().unwrap().clone()).unwrap();
    assert!(!all.contains("ten seconds") && !all.contains("\"k\""));
}
