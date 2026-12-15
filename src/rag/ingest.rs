//! Dataset ingestion: PDF -> pages -> chunks -> embeddings -> pgvector (idempotent).

use super::{chunk, pdf, store, voyage::Voyage};
use sha2::{Digest, Sha256};
use sqlx::PgPool;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone, Copy)]
pub struct IngestOptions {
    /// Re-process files even when neither the file nor the chunking settings changed.
    pub force: bool,
    pub chunk_size: usize,
    pub chunk_overlap: usize,
}

impl Default for IngestOptions {
    fn default() -> Self {
        Self {
            force: false,
            chunk_size: chunk::DEFAULT_CHUNK_SIZE,
            chunk_overlap: chunk::DEFAULT_CHUNK_OVERLAP,
        }
    }
}

#[derive(Debug, Default, serde::Serialize)]
pub struct Report {
    /// Totals in the database after this run.
    pub documents: i64,
    pub chunks: i64,
    pub documents_indexed: usize,
    pub documents_unchanged: usize,
    pub documents_removed: u64,
    pub chunks_inserted: usize,
    pub chunks_kept: usize,
    pub chunks_removed: usize,
    pub embedded: usize,
    pub skipped: Vec<(String, String)>,
    pub duration_ms: u64,
}

/// What identifies the processing of a file: its bytes plus the chunking settings.
fn signature(bytes: &[u8], opts: &IngestOptions) -> String {
    let sha: String = Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    // "p1" = chunks carry a product header (rag::product); bump it when the stamped text changes.
    format!("p1:{sha}:{}:{}", opts.chunk_size, opts.chunk_overlap)
}

pub async fn ingest_dir(
    pool: &PgPool,
    voyage: &Voyage,
    dir: &Path,
    opts: IngestOptions,
) -> anyhow::Result<Report> {
    let started = Instant::now();
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .map_err(|e| anyhow::anyhow!("cannot read {}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("pdf")))
        .collect();
    files.sort();
    let present: Vec<String> = files
        .iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().to_string())
        .collect();
    let mut report = Report::default();
    for path in files {
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        match ingest_file(pool, voyage, &path, &name, &opts).await {
            Ok(None) => report.documents_unchanged += 1,
            Ok(Some((out, embedded))) => {
                report.documents_indexed += 1;
                report.chunks_inserted += out.inserted as usize;
                report.chunks_kept += out.kept as usize;
                report.chunks_removed += out.removed as usize;
                report.embedded += embedded;
            }
            Err(e) => {
                // A bad file never stops the run.
                tracing::warn!(file = %name, reason = %e, "skipping file");
                report.skipped.push((name, e.to_string()));
            }
        }
    }
    // Files removed from the dataset must not stay searchable.
    report.documents_removed = store::prune_documents(pool, &present).await?;
    let c = store::counts(pool).await?;
    report.documents = c.documents;
    report.chunks = c.chunks;
    report.duration_ms = started.elapsed().as_millis() as u64;
    tracing::info!(
        documents = report.documents,
        chunks = report.chunks,
        skipped = report.skipped.len(),
        duration_ms = report.duration_ms,
        indexed = report.documents_indexed,
        unchanged = report.documents_unchanged,
        removed = report.documents_removed,
        embedded = report.embedded,
        "ingest finished"
    );
    Ok(report)
}

/// None when unchanged; otherwise what changed and how many chunks were embedded.
async fn ingest_file(
    pool: &PgPool,
    voyage: &Voyage,
    path: &Path,
    name: &str,
    opts: &IngestOptions,
) -> anyhow::Result<Option<(store::SyncOutcome, usize)>> {
    let bytes = std::fs::read(path)?;
    anyhow::ensure!(!bytes.is_empty(), "empty file");
    let sig = signature(&bytes, opts);
    if !opts.force && store::document_sha(pool, name).await?.as_deref() == Some(sig.as_str()) {
        return Ok(None);
    }
    let pages = pdf::extract_pages(path).await?;
    let mut chunks = chunk::split_pages(&pages, opts.chunk_size, opts.chunk_overlap)?;
    super::product::stamp(name, &mut chunks);
    anyhow::ensure!(!chunks.is_empty(), "no chunks produced");

    // Embed only chunks the database does not have yet (identified by content hash).
    let existing: HashSet<String> = store::existing_hashes(pool, name).await?;
    let mut to_embed: Vec<(String, String)> = Vec::new();
    let mut seen = HashSet::new();
    for c in &chunks {
        let h = chunk::content_hash(name, c.page, &c.content);
        if !existing.contains(&h) && seen.insert(h.clone()) {
            to_embed.push((h, c.content.clone()));
        }
    }
    let texts: Vec<String> = to_embed.iter().map(|(_, t)| t.clone()).collect();
    let vectors = if texts.is_empty() {
        vec![]
    } else {
        voyage.embed(&texts, "document").await?
    };
    let embeddings: HashMap<String, Vec<f32>> =
        to_embed.into_iter().map(|(h, _)| h).zip(vectors).collect();

    let out =
        store::sync_document(pool, name, &sig, pages.len() as i32, &chunks, &embeddings).await?;
    tracing::info!(file = %name, pages = pages.len(), chunks = chunks.len(), inserted = out.inserted,
        kept = out.kept, removed = out.removed, "document indexed");
    Ok(Some((out, embeddings.len())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signature_changes_with_bytes_and_chunk_settings() {
        let a = IngestOptions::default();
        let s = signature(b"pdf bytes", &a);
        assert_eq!(s, signature(b"pdf bytes", &a));
        assert_ne!(s, signature(b"other bytes", &a));
        assert_ne!(
            s,
            signature(
                b"pdf bytes",
                &IngestOptions {
                    chunk_size: 500,
                    ..a
                }
            )
        );
        assert_ne!(
            s,
            signature(
                b"pdf bytes",
                &IngestOptions {
                    chunk_overlap: 60,
                    ..a
                }
            )
        );
        assert!(s.ends_with(":800:120"));
    }
}
