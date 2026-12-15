//! Voyage AI embeddings client (`voyage-3.5`, 1024 dimensions).

use anyhow::{Context, bail};
use serde::Deserialize;
use serde_json::json;

pub const DIM: usize = 1024;
const BATCH: usize = 64;
const MAX_ATTEMPTS: u32 = 5;

#[derive(Clone)]
pub struct Voyage {
    http: reqwest::Client,
    base_url: String,
    api_key: String,
    model: String,
    /// First retry delay; doubles on every attempt (1s, 2s, 4s, 8s).
    backoff: std::time::Duration,
}

#[derive(Deserialize)]
struct Resp {
    data: Vec<Item>,
}
#[derive(Deserialize)]
struct Item {
    index: usize,
    embedding: Vec<f32>,
}

impl Voyage {
    pub fn new(base_url: &str, api_key: &str, model: &str) -> Self {
        Self {
            http: reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(60))
                .build()
                .expect("http client"),
            base_url: base_url.trim_end_matches('/').to_string(),
            api_key: api_key.to_string(),
            model: model.to_string(),
            backoff: std::time::Duration::from_secs(1),
        }
    }

    pub fn with_backoff(mut self, base: std::time::Duration) -> Self {
        self.backoff = base;
        self
    }

    /// One embeddings request with retries for 429, 5xx and network errors.
    async fn post_with_retry(&self, body: &serde_json::Value) -> anyhow::Result<reqwest::Response> {
        let mut delay = self.backoff;
        for attempt in 1..=MAX_ATTEMPTS {
            let result = self
                .http
                .post(format!("{}/embeddings", self.base_url))
                .bearer_auth(&self.api_key)
                .json(body)
                .send()
                .await;
            let retry_after = match &result {
                Ok(r) if r.status().is_success() => return Ok(result.unwrap()),
                Ok(r) if r.status().as_u16() == 429 || r.status().is_server_error() => {
                    // Honour Retry-After (seconds) when the server sends it.
                    r.headers()
                        .get(reqwest::header::RETRY_AFTER)
                        .and_then(|v| v.to_str().ok())
                        .and_then(|v| v.parse::<u64>().ok())
                        .map(std::time::Duration::from_secs)
                }
                Ok(r) => {
                    // Other 4xx are our fault (bad key, bad input): retrying cannot help.
                    // Status only: the body could echo request content.
                    bail!("voyage returned HTTP {}", r.status());
                }
                Err(_) => None,
            };
            if attempt == MAX_ATTEMPTS {
                return match result {
                    Ok(r) => Err(anyhow::anyhow!(
                        "voyage returned HTTP {} after {MAX_ATTEMPTS} attempts",
                        r.status()
                    )),
                    Err(_) => Err(anyhow::anyhow!(
                        "voyage request failed after {MAX_ATTEMPTS} attempts"
                    )),
                };
            }
            let wait = retry_after
                .unwrap_or(delay)
                .min(std::time::Duration::from_secs(30));
            tracing::warn!(
                attempt,
                wait_ms = wait.as_millis() as u64,
                "voyage request failed; retrying"
            );
            tokio::time::sleep(wait).await;
            delay *= 2;
        }
        unreachable!("loop returns on the last attempt")
    }

    /// `input_type` is "document" for chunks and "query" for questions.
    pub async fn embed(&self, texts: &[String], input_type: &str) -> anyhow::Result<Vec<Vec<f32>>> {
        let mut all = Vec::with_capacity(texts.len());
        for batch in texts.chunks(BATCH) {
            let resp = self
                .post_with_retry(&json!({
                    "input": batch,
                    "model": self.model,
                    "input_type": input_type,
                    "output_dimension": DIM,
                }))
                .await?;
            let mut body: Resp = resp.json().await.context("voyage response parse")?;
            body.data.sort_by_key(|i| i.index);
            if body.data.len() != batch.len() {
                bail!(
                    "voyage returned {} embeddings for {} inputs",
                    body.data.len(),
                    batch.len()
                );
            }
            for item in body.data {
                if item.embedding.len() != DIM {
                    bail!("unexpected embedding dimension {}", item.embedding.len());
                }
                all.push(item.embedding);
            }
        }
        Ok(all)
    }
}

/// pgvector text literal: `[0.1,0.2,...]`.
pub fn to_pg_vector(v: &[f32]) -> String {
    let mut s = String::with_capacity(v.len() * 10 + 2);
    s.push('[');
    for (i, x) in v.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&x.to_string());
    }
    s.push(']');
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        Json, Router, extract::State, http::StatusCode, response::IntoResponse, routing::post,
    };
    use serde_json::Value;
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    };
    use std::time::Duration;

    #[test]
    fn pg_vector_literal() {
        assert_eq!(to_pg_vector(&[0.5, -1.0, 2.0]), "[0.5,-1,2]");
    }

    #[derive(Clone, Default)]
    struct Mock {
        calls: Arc<AtomicUsize>,
        /// Statuses returned before the first success, in order.
        failures: Arc<Mutex<Vec<u16>>>,
        last_body: Arc<Mutex<Value>>,
    }

    async fn handler(State(m): State<Mock>, Json(b): Json<Value>) -> impl IntoResponse {
        m.calls.fetch_add(1, Ordering::SeqCst);
        *m.last_body.lock().unwrap() = b.clone();
        let fail = {
            let mut f = m.failures.lock().unwrap();
            if f.is_empty() {
                None
            } else {
                Some(f.remove(0))
            }
        };
        if let Some(code) = fail {
            return (StatusCode::from_u16(code).unwrap(), "upstream says sk-leak").into_response();
        }
        let n = b["input"].as_array().unwrap().len();
        // Out of order to prove sorting by index.
        let data: Vec<Value> = (0..n)
            .rev()
            .map(|i| json!({"index": i, "embedding": vec![i as f32; DIM]}))
            .collect();
        Json(json!({"data": data})).into_response()
    }

    async fn mock(failures: Vec<u16>) -> (Voyage, Mock) {
        let m = Mock {
            failures: Arc::new(Mutex::new(failures)),
            ..Default::default()
        };
        let app = Router::new()
            .route("/embeddings", post(handler))
            .with_state(m.clone());
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
        let v = Voyage::new(&format!("http://{addr}"), "my-secret-key", "voyage-3.5")
            .with_backoff(Duration::from_millis(1));
        (v, m)
    }

    #[tokio::test]
    async fn embeds_in_batches_and_keeps_order() {
        let (v, m) = mock(vec![]).await;
        let texts: Vec<String> = (0..70).map(|i| format!("t{i}")).collect();
        let out = v.embed(&texts, "document").await.unwrap();
        assert_eq!(out.len(), 70);
        assert_eq!(out[3][0], 3.0);
        assert_eq!(out[66][0], 2.0); // second batch restarts index at 0
        assert_eq!(m.calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn request_carries_model_input_type_and_dimension() {
        let (v, m) = mock(vec![]).await;
        v.embed(&["x".into()], "document").await.unwrap();
        let b = m.last_body.lock().unwrap().clone();
        assert_eq!(b["model"], "voyage-3.5");
        assert_eq!(b["input_type"], "document");
        assert_eq!(b["output_dimension"], 1024);
    }

    #[tokio::test]
    async fn retries_429_and_5xx_with_backoff_then_succeeds() {
        let (v, m) = mock(vec![429, 503, 500]).await;
        let out = v.embed(&["x".into()], "document").await.unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(
            m.calls.load(Ordering::SeqCst),
            4,
            "three failures + one success"
        );
    }

    #[tokio::test]
    async fn gives_up_after_max_attempts_without_leaking_body_or_key() {
        let (v, m) = mock(vec![500; 20]).await;
        let err = v
            .embed(&["x".into()], "query")
            .await
            .unwrap_err()
            .to_string();
        assert_eq!(m.calls.load(Ordering::SeqCst), MAX_ATTEMPTS as usize);
        assert!(err.contains("500") && !err.contains("sk-leak") && !err.contains("my-secret-key"));
    }

    #[tokio::test]
    async fn client_errors_are_not_retried() {
        let (v, m) = mock(vec![401]).await;
        let err = v
            .embed(&["x".into()], "query")
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("401") && !err.contains("sk-leak"));
        assert_eq!(m.calls.load(Ordering::SeqCst), 1);
    }
}
