//! Hybrid retrieval: vector similarity + keyword rank fused with reciprocal rank fusion.

use super::{
    store,
    voyage::{Voyage, to_pg_vector},
};
use serde::Serialize;
use sqlx::{PgPool, Row};

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Hit {
    pub chunk_id: i64,
    pub file_name: String,
    pub page: i32,
    pub position: i32,
    pub content: String,
    /// Fused (RRF) rank score; used for ordering.
    pub score: f64,
    /// Cosine similarity to the query; used for the abstain threshold.
    pub similarity: f64,
}

#[derive(Debug, PartialEq)]
pub enum Decision {
    Answer,
    Abstain,
}

/// Abstain unless the best chunk is at least `min_similarity` similar to the question.
pub fn decide(hits: &[Hit], min_similarity: f64) -> Decision {
    let best = hits.iter().map(|h| h.similarity).fold(f64::MIN, f64::max);
    if hits.is_empty() || best < min_similarity {
        Decision::Abstain
    } else {
        Decision::Answer
    }
}

/// Build an OR tsquery from free text; only alphanumerics survive (no operator injection).
pub fn keyword_query(text: &str) -> String {
    let mut seen = std::collections::BTreeSet::new();
    let words: Vec<String> = text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.chars().count() > 2)
        .map(|w| w.to_lowercase())
        .filter(|w| seen.insert(w.clone()))
        .take(24)
        .collect();
    words.join(" | ")
}

#[derive(Clone)]
pub struct Retriever {
    pub pool: PgPool,
    pub voyage: Voyage,
    pub top_k: usize,
}

const SQL: &str = "
WITH q AS (SELECT $1::vector AS v, to_tsquery('english', NULLIF($2, '')) AS t),
vec AS (
    SELECT id, row_number() OVER (ORDER BY embedding <=> (SELECT v FROM q)) AS rn
    FROM chunks ORDER BY embedding <=> (SELECT v FROM q) LIMIT 20
),
kw AS (
    SELECT id, row_number() OVER (ORDER BY ts_rank_cd(tsv, (SELECT t FROM q)) DESC) AS rn
    FROM chunks WHERE tsv @@ (SELECT t FROM q)
    ORDER BY ts_rank_cd(tsv, (SELECT t FROM q)) DESC LIMIT 20
)
SELECT c.id, c.file_name, c.page, c.position, c.content,
       (COALESCE(1.0 / (60 + vec.rn), 0) + COALESCE(1.0 / (60 + kw.rn), 0))::float8 AS score,
       (1 - (c.embedding <=> (SELECT v FROM q)))::float8 AS similarity
FROM chunks c
LEFT JOIN vec ON vec.id = c.id
LEFT JOIN kw ON kw.id = c.id
WHERE vec.id IS NOT NULL OR kw.id IS NOT NULL
ORDER BY score DESC
LIMIT $3";

impl Retriever {
    pub async fn search(&self, question: &str) -> anyhow::Result<Vec<Hit>> {
        let emb = self.voyage.embed(&[question.to_string()], "query").await?;
        search_with_embedding(&self.pool, &emb[0], question, self.top_k).await
    }
}

pub async fn search_with_embedding(
    pool: &PgPool,
    emb: &[f32],
    question: &str,
    k: usize,
) -> anyhow::Result<Vec<Hit>> {
    let rows = sqlx::query(SQL)
        .bind(to_pg_vector(emb))
        .bind(keyword_query(question))
        .bind(k as i64)
        .fetch_all(pool)
        .await?;
    let _ = store::counts; // keep module linked for docs
    Ok(rows
        .iter()
        .map(|r| Hit {
            chunk_id: r.get("id"),
            file_name: r.get("file_name"),
            page: r.get("page"),
            position: r.get("position"),
            content: r.get("content"),
            score: r.get("score"),
            similarity: r.get("similarity"),
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hit(sim: f64) -> Hit {
        Hit {
            chunk_id: 1,
            file_name: "a.pdf".into(),
            page: 1,
            position: 0,
            content: "x".into(),
            score: 0.1,
            similarity: sim,
        }
    }

    #[test]
    fn abstains_when_empty_or_below_threshold() {
        assert_eq!(decide(&[], 0.35), Decision::Abstain);
        assert_eq!(decide(&[hit(0.2), hit(0.3)], 0.35), Decision::Abstain);
        assert_eq!(decide(&[hit(0.2), hit(0.6)], 0.35), Decision::Answer);
    }

    #[test]
    fn keyword_query_is_sanitized() {
        assert_eq!(
            keyword_query("Reset the device?! (factory) reset"),
            "reset | the | device | factory"
        );
        assert_eq!(keyword_query("'; DROP TABLE x; -- & | !"), "drop | table");
        assert_eq!(keyword_query("a b"), "");
    }
}
