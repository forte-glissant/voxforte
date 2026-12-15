//! Integration tests against PostgreSQL + pgvector.
//! Needs Postgres + pgvector (see compose.dev.yml): DATABASE_URL=postgres://<user>:<password>@127.0.0.1:55433/<db> cargo test

use axum::{Json, Router, routing::post};
use serde_json::{Value, json};
use sqlx::PgPool;
use voxforte::rag::{
    chunk::NewChunk,
    ingest, retrieve, store,
    voyage::{DIM, Voyage},
};

fn onehot(i: usize) -> Vec<f32> {
    let mut v = vec![0.0; DIM];
    v[i] = 1.0;
    v
}

fn chunk(pos: i32, text: &str) -> NewChunk {
    NewChunk {
        page: 1,
        position: pos,
        content: text.into(),
    }
}

static EMBEDDED_TEXTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

async fn mock_voyage() -> Voyage {
    async fn handler(Json(b): Json<Value>) -> Json<Value> {
        EMBEDDED_TEXTS.fetch_add(
            b["input"].as_array().unwrap().len(),
            std::sync::atomic::Ordering::SeqCst,
        );
        let data: Vec<Value> = b["input"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(i, _)| json!({"index": i, "embedding": onehot(i % DIM)}))
            .collect();
        Json(json!({"data": data}))
    }
    let app = Router::new().route("/embeddings", post(handler));
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    Voyage::new(&format!("http://{addr}"), "test-key", "voyage-3.5")
}

#[sqlx::test(migrations = "./migrations")]
async fn re_ingest_replaces_instead_of_duplicating(pool: PgPool) {
    let chunks = vec![
        chunk(0, "alpha text for chunk zero"),
        chunk(1, "beta text for chunk one"),
    ];
    let embs = vec![onehot(0), onehot(1)];
    for _ in 0..3 {
        store::replace_document(&pool, "a.pdf", "sha1", 1, &chunks, &embs)
            .await
            .unwrap();
    }
    let c = store::counts(&pool).await.unwrap();
    assert_eq!((c.documents, c.chunks), (1, 2));
    assert_eq!(
        store::document_sha(&pool, "a.pdf")
            .await
            .unwrap()
            .as_deref(),
        Some("sha1")
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn hybrid_search_ranks_vector_and_keyword_and_reports_similarity(pool: PgPool) {
    let chunks = vec![
        chunk(0, "Operating temperature range is 0 to 40 degrees Celsius."),
        chunk(
            1,
            "To reset the device hold the power button for ten seconds.",
        ),
        chunk(2, "Cleaning instructions: wipe with a dry cloth."),
    ];
    store::replace_document(
        &pool,
        "m.pdf",
        "s",
        1,
        &chunks,
        &[onehot(0), onehot(1), onehot(2)],
    )
    .await
    .unwrap();
    let hits = retrieve::search_with_embedding(&pool, &onehot(1), "how to reset the device", 5)
        .await
        .unwrap();
    assert_eq!(hits[0].position, 1);
    assert!((hits[0].similarity - 1.0).abs() < 1e-6);
    assert_eq!(hits[0].file_name, "m.pdf");
    // orthogonal vectors have similarity 0 -> abstain gate trips for an unrelated query embedding
    let far = retrieve::search_with_embedding(&pool, &onehot(500), "zzzz qqqq", 5)
        .await
        .unwrap();
    assert_eq!(retrieve::decide(&far, 0.35), retrieve::Decision::Abstain);
    assert_eq!(retrieve::decide(&hits, 0.35), retrieve::Decision::Answer);
}

#[sqlx::test(migrations = "./migrations")]
async fn conversation_memory_returns_last_messages_in_order(pool: PgPool) {
    for i in 0..6 {
        let role = if i % 2 == 0 { "user" } else { "assistant" };
        store::save_message(&pool, "s1", role, &format!("m{i}"))
            .await
            .unwrap();
    }
    store::save_message(&pool, "other", "user", "x")
        .await
        .unwrap();
    let m = store::recent_messages(&pool, "s1", 4).await.unwrap();
    assert_eq!(
        m.iter().map(|x| x.1.as_str()).collect::<Vec<_>>(),
        vec!["m2", "m3", "m4", "m5"]
    );
    store::clear_session(&pool, "s1").await.unwrap();
    assert!(
        store::recent_messages(&pool, "s1", 4)
            .await
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        store::recent_messages(&pool, "other", 4)
            .await
            .unwrap()
            .len(),
        1
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn ingest_dir_skips_bad_files_and_is_idempotent(pool: PgPool) {
    let dir = std::env::temp_dir().join(format!("vox-ing-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let real = std::fs::read_dir("data/manuals")
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    std::fs::copy(&real, dir.join("good.pdf")).unwrap();
    std::fs::write(dir.join("empty.pdf"), b"").unwrap();
    std::fs::write(dir.join("corrupt.pdf"), b"not a pdf").unwrap();
    std::fs::write(dir.join("notes.txt"), b"ignored").unwrap();

    let voyage = mock_voyage().await;
    let r1 = ingest::ingest_dir(&pool, &voyage, &dir, ingest::IngestOptions::default())
        .await
        .unwrap();
    assert_eq!(r1.documents_indexed, 1);
    assert_eq!(r1.skipped.len(), 2);
    assert!(r1.chunks_inserted > 0 && r1.embedded == r1.chunks_inserted);
    let after1 = store::counts(&pool).await.unwrap();

    let r2 = ingest::ingest_dir(&pool, &voyage, &dir, ingest::IngestOptions::default())
        .await
        .unwrap();
    assert_eq!((r2.documents_indexed, r2.documents_unchanged), (0, 1));
    let after2 = store::counts(&pool).await.unwrap();
    assert_eq!(
        (after1.documents, after1.chunks),
        (after2.documents, after2.chunks)
    );

    // --force re-indexes unchanged files.
    let rf = ingest::ingest_dir(
        &pool,
        &voyage,
        &dir,
        ingest::IngestOptions {
            force: true,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!((rf.documents_indexed, rf.documents_unchanged), (1, 0));
    let afterf = store::counts(&pool).await.unwrap();
    assert_eq!(afterf.chunks, after1.chunks);

    // A file removed from the dataset is pruned from the index; a skipped (bad) file never was in it.
    std::fs::remove_file(dir.join("good.pdf")).unwrap();
    let r3 = ingest::ingest_dir(&pool, &voyage, &dir, ingest::IngestOptions::default())
        .await
        .unwrap();
    assert_eq!(r3.documents_removed, 1);
    let after3 = store::counts(&pool).await.unwrap();
    assert_eq!((after3.documents, after3.chunks), (0, 0));
    std::fs::remove_dir_all(dir).ok();
}

#[sqlx::test(migrations = "./migrations")]
async fn sync_is_keyed_by_content_hash_and_embeds_only_what_is_new(pool: PgPool) {
    use std::collections::HashMap;
    use voxforte::rag::chunk::content_hash;
    let a = chunk(0, "alpha text for chunk zero");
    let b = chunk(1, "beta text for chunk one");
    let first = store::replace_document(
        &pool,
        "m.pdf",
        "s1",
        1,
        &[a.clone(), b.clone()],
        &[onehot(0), onehot(1)],
    )
    .await
    .unwrap();
    assert_eq!((first.inserted, first.kept, first.removed), (2, 0, 0));

    // Same chunks again: ON CONFLICT DO NOTHING, nothing inserted, no embeddings needed.
    let again = store::sync_document(
        &pool,
        "m.pdf",
        "s1",
        1,
        &[a.clone(), b.clone()],
        &HashMap::new(),
    )
    .await
    .unwrap();
    assert_eq!((again.inserted, again.kept, again.removed), (0, 2, 0));
    assert_eq!(store::counts(&pool).await.unwrap().chunks, 2);

    // The document changes: `b` moves to position 5 and disappears, `c` is new.
    let b_moved = NewChunk {
        position: 5,
        ..b.clone()
    };
    let c = chunk(1, "gamma brand new chunk text");
    let hc = content_hash("m.pdf", c.page, &c.content);
    let new_embeddings = HashMap::from([(hc, onehot(2))]);
    let out = store::sync_document(
        &pool,
        "m.pdf",
        "s2",
        1,
        &[a.clone(), c.clone()],
        &new_embeddings,
    )
    .await
    .unwrap();
    assert_eq!((out.inserted, out.kept, out.removed), (1, 1, 1));
    let _ = b_moved;
    let hashes = store::existing_hashes(&pool, "m.pdf").await.unwrap();
    assert_eq!(hashes.len(), 2);
    assert!(hashes.contains(&content_hash("m.pdf", a.page, &a.content)));
    assert!(
        !hashes.contains(&content_hash("m.pdf", b.page, &b.content)),
        "stale chunk removed"
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn identical_text_on_different_pages_keeps_both_citations(pool: PgPool) {
    let p1 = NewChunk {
        page: 1,
        position: 0,
        content: "Repeated header text on every page".into(),
    };
    let p2 = NewChunk {
        page: 2,
        position: 1,
        content: "Repeated header text on every page".into(),
    };
    store::replace_document(&pool, "m.pdf", "s", 2, &[p1, p2], &[onehot(0), onehot(0)])
        .await
        .unwrap();
    assert_eq!(store::counts(&pool).await.unwrap().chunks, 2);
}

#[sqlx::test(migrations = "./migrations")]
async fn changing_chunk_settings_reindexes_and_unchanged_runs_embed_nothing(pool: PgPool) {
    let dir = std::env::temp_dir().join(format!("vox-opt-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let real = std::fs::read_dir("data/manuals")
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    std::fs::copy(&real, dir.join("good.pdf")).unwrap();
    let voyage = mock_voyage().await;
    let big = ingest::IngestOptions {
        chunk_size: 1200,
        chunk_overlap: 100,
        force: false,
    };
    let small = ingest::IngestOptions {
        chunk_size: 500,
        chunk_overlap: 60,
        force: false,
    };

    let r1 = ingest::ingest_dir(&pool, &voyage, &dir, big).await.unwrap();
    let n_big = r1.chunks;
    // unchanged file + unchanged settings: skipped entirely
    let before = EMBEDDED_TEXTS.load(std::sync::atomic::Ordering::SeqCst);
    let r2 = ingest::ingest_dir(&pool, &voyage, &dir, big).await.unwrap();
    assert_eq!((r2.documents_indexed, r2.documents_unchanged), (0, 1));
    assert_eq!(
        EMBEDDED_TEXTS.load(std::sync::atomic::Ordering::SeqCst),
        before
    );
    // --force on unchanged content: re-processed but nothing new to embed
    let r3 = ingest::ingest_dir(
        &pool,
        &voyage,
        &dir,
        ingest::IngestOptions { force: true, ..big },
    )
    .await
    .unwrap();
    assert_eq!(
        (r3.documents_indexed, r3.embedded, r3.chunks_inserted),
        (1, 0, 0)
    );
    // smaller chunks: re-indexed automatically, more (and different) chunks
    let r4 = ingest::ingest_dir(&pool, &voyage, &dir, small)
        .await
        .unwrap();
    assert_eq!(r4.documents_indexed, 1);
    assert!(r4.chunks > n_big, "{} vs {n_big}", r4.chunks);
    assert!(r4.duration_ms < 120_000);
    std::fs::remove_dir_all(dir).ok();
}

#[sqlx::test(migrations = "./migrations")]
async fn search_returns_vector_text_and_fused_scores_per_lane(pool: PgPool) {
    let chunks = vec![
        chunk(0, "Reset procedure: hold the power button for ten seconds."),
        chunk(1, "Cleaning instructions: wipe with a dry cloth."),
        chunk(2, "Mounting: use the supplied safety cable."),
    ];
    // chunk 0 is the best vector match AND the only keyword match; chunk 1 is vector-only.
    store::replace_document(
        &pool,
        "m.pdf",
        "s",
        1,
        &chunks,
        &[onehot(0), onehot(1), onehot(2)],
    )
    .await
    .unwrap();
    let hits = retrieve::search_with_embedding(&pool, &onehot(0), "How do I reset the device?", 5)
        .await
        .unwrap();
    assert_eq!(hits.len(), 3, "both lanes together contribute candidates");
    let top = &hits[0];
    assert_eq!(top.position, 0);
    assert!(top.similarity > 0.99 && top.text_score > 0.0);
    // appears in both lanes: rrf = 1/(60+1) + 1/(60+1)
    assert!((top.score - 2.0 / 61.0).abs() < 1e-9, "rrf {}", top.score);
    let vector_only = hits.iter().find(|h| h.position == 1).unwrap();
    assert_eq!(vector_only.text_score, 0.0, "no keyword match");
    assert!(vector_only.score < top.score);
    // top-k is respected
    let one = retrieve::search_with_embedding(&pool, &onehot(0), "reset", 1)
        .await
        .unwrap();
    assert_eq!(one.len(), 1);
}
