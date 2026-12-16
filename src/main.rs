use std::net::SocketAddr;
use voxforte::{
    agent::Brain,
    config::Config,
    rag::{
        ingest,
        retrieve::{self, Retriever},
        store,
        voyage::Voyage,
    },
    routes,
};

/// Value after `--flag` (also accepts `--flag=value`).
fn flag_value(args: &[String], flag: &str) -> Option<String> {
    args.iter().enumerate().find_map(|(i, a)| {
        if a == flag {
            args.get(i + 1).cloned()
        } else {
            a.strip_prefix(&format!("{flag}=")).map(str::to_string)
        }
    })
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Container HEALTHCHECK: runs every 30 s, so it skips logging, config warnings and the database.
    if std::env::args().nth(1).as_deref() == Some("healthcheck") {
        return voxforte::healthcheck::check(Config::from_env().port).await;
    }

    tracing_subscriber::fmt()
        .json()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info,pdf_extract=error,lopdf=error".into()),
        )
        .init();

    let cfg = Config::from_env();
    let missing = cfg.missing_env();
    if !missing.is_empty() {
        tracing::warn!(missing = ?missing, "missing ENV variables; related modes are unavailable");
    }

    let pool = match &cfg.database_url {
        Some(url) => match store::connect(url).await {
            Ok(p) => Some(p),
            Err(e) => {
                tracing::error!(error = %e, "database unavailable");
                None
            }
        },
        None => None,
    };

    let voyage = cfg
        .voyage_api_key
        .as_deref()
        .map(|k| Voyage::new(&cfg.voyage_base_url, k, &cfg.voyage_model));

    if std::env::args().nth(1).as_deref() == Some("ingest") {
        let (Some(pool), Some(voyage)) = (&pool, &voyage) else {
            anyhow::bail!("ingest needs DATABASE_URL and VOYAGE_API_KEY");
        };
        let args: Vec<String> = std::env::args().skip(2).collect();
        let dir = flag_value(&args, "--dir")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| cfg.manuals_dir.clone());
        let opts = ingest::IngestOptions {
            force: args.iter().any(|a| a == "--force"),
            chunk_size: cfg.chunk_size,
            chunk_overlap: cfg.chunk_overlap,
        };
        let report = ingest::ingest_dir(pool, voyage, &dir, opts).await?;
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    if std::env::args().nth(1).as_deref() == Some("probe") {
        // Calibration helper: show retrieval scores for questions; never calls the LLM.
        let (Some(pool), Some(voyage)) = (&pool, &voyage) else {
            anyhow::bail!("probe needs DATABASE_URL and VOYAGE_API_KEY");
        };
        let retriever = Retriever {
            pool: pool.clone(),
            voyage: voyage.clone(),
            top_k: cfg.top_k,
        };
        for q in std::env::args().skip(2) {
            let hits = retriever.search(&q).await?;
            let verdict = retrieve::decide(&hits, cfg.min_similarity);
            println!(
                "\nQ: {q}\n   decision at MIN_SIMILARITY={}: {verdict:?}",
                cfg.min_similarity
            );
            for h in &hits {
                let snippet: String = h
                    .content
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .chars()
                    .take(90)
                    .collect();
                println!(
                    "   sim={:.3} rrf={:.4} {} p{} | {snippet}",
                    h.similarity, h.score, h.file_name, h.page
                );
            }
        }
        return Ok(());
    }

    let brain = match (&pool, &voyage, &cfg.anthropic_api_key) {
        (Some(p), Some(v), Some(key)) => Some(Brain {
            anthropic_key: key.clone(),
            anthropic_base_url: std::env::var("ANTHROPIC_BASE_URL")
                .ok()
                .filter(|v| !v.is_empty()),
            model: cfg.chat_model.clone(),
            retriever: Retriever {
                pool: p.clone(),
                voyage: v.clone(),
                top_k: cfg.top_k,
            },
            min_similarity: cfg.min_similarity,
        }),
        _ => None,
    };

    // First start: index the dataset automatically when the chunks table is empty.
    if cfg.ingest_on_start
        && let (Some(p), Some(v)) = (pool.clone(), voyage.clone())
    {
        let dir = cfg.manuals_dir.clone();
        let opts = ingest::IngestOptions {
            force: false,
            chunk_size: cfg.chunk_size,
            chunk_overlap: cfg.chunk_overlap,
        };
        tokio::spawn(async move {
            match store::counts(&p).await {
                Ok(c) if c.chunks == 0 => {
                    tracing::info!("chunks table is empty; ingesting the dataset");
                    if let Err(e) = ingest::ingest_dir(&p, &v, &dir, opts).await {
                        tracing::error!(error = %e, "startup ingest failed");
                    }
                }
                Ok(c) => tracing::info!(
                    documents = c.documents,
                    chunks = c.chunks,
                    "index present; skipping startup ingest"
                ),
                Err(e) => tracing::error!(error = %e, "could not check the index"),
            }
        });
    }

    let state = routes::AppState::new(cfg.clone(), pool, brain);
    {
        let slot = state.speech.clone();
        let dir = cfg.models_dir.clone();
        let cache = cfg.cache_dir.clone();
        let gate = voxforte::speech::stt::SttGate {
            no_speech_max: cfg.stt_no_speech_max,
            min_avg_logprob: cfg.stt_min_avg_logprob,
        };
        let language = std::env::var("WHISPER_LANGUAGE").unwrap_or_else(|_| "auto".into());
        tokio::spawn(async move {
            if let Err(e) = voxforte::speech::models::ensure_models(&dir).await {
                tracing::error!(error = %e, "speech models unavailable; Speech mode disabled");
                return;
            }
            match tokio::task::spawn_blocking(move || {
                voxforte::speech::models::load_engine(&dir, &cache, &language, 2, gate)
            })
            .await
            {
                Ok(Ok(engine)) => {
                    let _ = slot.set(std::sync::Arc::new(engine));
                    tracing::info!("speech engine ready");
                }
                Ok(Err(e)) => {
                    tracing::error!(error = %e, "speech engine failed to load; Speech mode disabled")
                }
                Err(e) => tracing::error!(error = %e, "speech loader crashed"),
            }
        });
    }

    let addr = SocketAddr::from(([0, 0, 0, 0], cfg.port));
    let app = routes::build_router(state);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!(%addr, "voxforte listening");
    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::flag_value;

    fn v(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn parses_flag_values() {
        assert_eq!(
            flag_value(&v(&["--force", "--dir", "data/manuals"]), "--dir").as_deref(),
            Some("data/manuals")
        );
        assert_eq!(
            flag_value(&v(&["--dir=x/y"]), "--dir").as_deref(),
            Some("x/y")
        );
        assert_eq!(flag_value(&v(&["--force"]), "--dir"), None);
        assert_eq!(flag_value(&v(&["--dir"]), "--dir"), None);
    }
}
