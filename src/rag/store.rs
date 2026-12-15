//! PostgreSQL access: documents, chunks, conversation memory.

use super::chunk::{NewChunk, content_hash};
use super::voyage::to_pg_vector;
use sqlx::{PgPool, Row, postgres::PgPoolOptions};
use std::collections::{HashMap, HashSet};

pub async fn connect(url: &str) -> anyhow::Result<PgPool> {
    let pool = PgPoolOptions::new().max_connections(8).connect(url).await?;
    sqlx::migrate!("./migrations").run(&pool).await?;
    Ok(pool)
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct Counts {
    pub documents: i64,
    pub chunks: i64,
}

pub async fn counts(pool: &PgPool) -> anyhow::Result<Counts> {
    let documents: i64 = sqlx::query_scalar("SELECT count(*) FROM documents")
        .fetch_one(pool)
        .await?;
    let chunks: i64 = sqlx::query_scalar("SELECT count(*) FROM chunks")
        .fetch_one(pool)
        .await?;
    Ok(Counts { documents, chunks })
}

pub async fn document_sha(pool: &PgPool, file_name: &str) -> anyhow::Result<Option<String>> {
    Ok(
        sqlx::query_scalar("SELECT sha256 FROM documents WHERE file_name = $1")
            .bind(file_name)
            .fetch_optional(pool)
            .await?,
    )
}

pub async fn existing_hashes(pool: &PgPool, file_name: &str) -> anyhow::Result<HashSet<String>> {
    let rows: Vec<String> = sqlx::query_scalar(
        "SELECT c.content_hash FROM chunks c JOIN documents d ON d.id = c.doc_id WHERE d.file_name = $1",
    )
    .bind(file_name)
    .fetch_all(pool)
    .await?;
    Ok(rows.into_iter().collect())
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SyncOutcome {
    pub inserted: u64,
    pub removed: u64,
    pub kept: u64,
}

/// Bring a document's chunks in line with `chunks`, atomically and idempotently:
/// chunks are keyed by content hash, so unchanged ones stay (only their position is refreshed),
/// stale ones are deleted, and new ones are inserted with `ON CONFLICT DO NOTHING`.
/// `embeddings` maps content hash -> vector for the chunks that are new.
pub async fn sync_document(
    pool: &PgPool,
    file_name: &str,
    signature: &str,
    pages: i32,
    chunks: &[NewChunk],
    embeddings: &HashMap<String, Vec<f32>>,
) -> anyhow::Result<SyncOutcome> {
    let hashes: Vec<String> = chunks
        .iter()
        .map(|c| content_hash(file_name, c.page, &c.content))
        .collect();
    let mut tx = pool.begin().await?;
    let doc_id: i64 = sqlx::query_scalar(
        "INSERT INTO documents (file_name, sha256, pages) VALUES ($1, $2, $3)
         ON CONFLICT (file_name) DO UPDATE SET sha256 = EXCLUDED.sha256, pages = EXCLUDED.pages, indexed_at = now()
         RETURNING id",
    )
    .bind(file_name)
    .bind(signature)
    .bind(pages)
    .fetch_one(&mut *tx)
    .await?;
    let removed =
        sqlx::query("DELETE FROM chunks WHERE doc_id = $1 AND NOT (content_hash = ANY($2))")
            .bind(doc_id)
            .bind(&hashes)
            .execute(&mut *tx)
            .await?
            .rows_affected();
    let mut out = SyncOutcome {
        removed,
        ..Default::default()
    };
    for (c, h) in chunks.iter().zip(&hashes) {
        let inserted = match embeddings.get(h) {
            Some(e) => sqlx::query(
                "INSERT INTO chunks (doc_id, file_name, page, position, content, content_hash, embedding)
                 VALUES ($1, $2, $3, $4, $5, $6, $7::vector)
                 ON CONFLICT (doc_id, content_hash) DO NOTHING",
            )
            .bind(doc_id)
            .bind(file_name)
            .bind(c.page)
            .bind(c.position)
            .bind(&c.content)
            .bind(h)
            .bind(to_pg_vector(e))
            .execute(&mut *tx)
            .await?
            .rows_affected(),
            None => 0,
        };
        if inserted == 1 {
            out.inserted += 1;
        } else {
            sqlx::query("UPDATE chunks SET position = $3 WHERE doc_id = $1 AND content_hash = $2")
                .bind(doc_id)
                .bind(h)
                .bind(c.position)
                .execute(&mut *tx)
                .await?;
            out.kept += 1;
        }
    }
    tx.commit().await?;
    Ok(out)
}

/// Convenience for tests and small callers: every chunk comes with its embedding.
pub async fn replace_document(
    pool: &PgPool,
    file_name: &str,
    signature: &str,
    pages: i32,
    chunks: &[NewChunk],
    embeddings: &[Vec<f32>],
) -> anyhow::Result<SyncOutcome> {
    anyhow::ensure!(
        chunks.len() == embeddings.len(),
        "chunk/embedding count mismatch"
    );
    let map = chunks
        .iter()
        .zip(embeddings)
        .map(|(c, e)| (content_hash(file_name, c.page, &c.content), e.clone()))
        .collect();
    sync_document(pool, file_name, signature, pages, chunks, &map).await
}

pub async fn save_message(
    pool: &PgPool,
    session: &str,
    role: &str,
    content: &str,
) -> anyhow::Result<()> {
    sqlx::query("INSERT INTO messages (session_id, role, content) VALUES ($1, $2, $3)")
        .bind(session)
        .bind(role)
        .bind(content)
        .execute(pool)
        .await?;
    Ok(())
}

/// Last `limit` messages of a session, oldest first, as (role, content).
pub async fn recent_messages(
    pool: &PgPool,
    session: &str,
    limit: i64,
) -> anyhow::Result<Vec<(String, String)>> {
    let rows = sqlx::query(
        "SELECT role, content FROM (
             SELECT id, role, content FROM messages WHERE session_id = $1 ORDER BY id DESC LIMIT $2
         ) t ORDER BY id ASC",
    )
    .bind(session)
    .bind(limit)
    .fetch_all(pool)
    .await?;
    Ok(rows
        .iter()
        .map(|r| (r.get("role"), r.get("content")))
        .collect())
}

pub async fn clear_session(pool: &PgPool, session: &str) -> anyhow::Result<()> {
    sqlx::query("DELETE FROM messages WHERE session_id = $1")
        .bind(session)
        .execute(pool)
        .await?;
    Ok(())
}

/// Delete documents (and their chunks) whose file is no longer in the dataset. Returns how many.
pub async fn prune_documents(pool: &PgPool, keep: &[String]) -> anyhow::Result<u64> {
    let r = sqlx::query("DELETE FROM documents WHERE NOT (file_name = ANY($1))")
        .bind(keep)
        .execute(pool)
        .await?;
    Ok(r.rows_affected())
}
