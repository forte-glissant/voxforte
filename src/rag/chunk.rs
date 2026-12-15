//! Recursive character splitting of page text into chunks with source metadata.

use serde::Serialize;
use text_splitter::{ChunkConfig, TextSplitter};

pub const DEFAULT_CHUNK_SIZE: usize = 800;
pub const DEFAULT_CHUNK_OVERLAP: usize = 120;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct NewChunk {
    pub page: i32,
    pub position: i32,
    pub content: String,
}

/// Stable id of a chunk: SHA-256 of `file|page|content`. Same text on the same page of the
/// same file always gets the same hash, which makes ingestion idempotent.
pub fn content_hash(file_name: &str, page: i32, content: &str) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(format!("{file_name}|{page}|{content}").as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Split pages (1-based page numbers) into chunks of at most `size` characters with `overlap`
/// characters shared between neighbours. Blank and garbled pieces are skipped.
pub fn split_pages(pages: &[String], size: usize, overlap: usize) -> anyhow::Result<Vec<NewChunk>> {
    anyhow::ensure!(
        size > 0 && overlap < size,
        "CHUNK_OVERLAP must be smaller than CHUNK_SIZE"
    );
    let config = ChunkConfig::new(size).with_overlap(overlap)?;
    let splitter = TextSplitter::new(config);
    let mut out = Vec::new();
    let mut position = 0;
    for (i, page) in pages.iter().enumerate() {
        let text = normalize(page);
        if text.is_empty() {
            continue;
        }
        for piece in splitter.chunks(&text) {
            let piece = piece.trim();
            if piece.len() < 20 || is_garbled(piece) {
                continue;
            }
            out.push(NewChunk {
                page: i as i32 + 1,
                position,
                content: piece.to_string(),
            });
            position += 1;
        }
    }
    Ok(out)
}

/// Text with broken font encoding (e.g. spaces extracted as `æ`) or mostly symbols is noise:
/// it pollutes retrieval and abstain scores, so it is not indexed.
/// Text whose font encoding is broken (spaces extracted as `æ`): a different extractor can recover it.
pub fn encoding_broken(text: &str) -> bool {
    text.matches('\u{e6}').count() >= 3
}

pub fn is_garbled(text: &str) -> bool {
    let ae = text.matches('\u{e6}').count();
    let non_space = text.chars().filter(|c| !c.is_whitespace()).count().max(1);
    let alnum = text.chars().filter(|c| c.is_alphanumeric()).count();
    ae >= 3 || (alnum as f64 / non_space as f64) < 0.5
}

fn normalize(s: &str) -> String {
    s.lines()
        .map(|l| l.trim_end())
        .collect::<Vec<_>>()
        .join("\n")
        .trim()
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_long_page_and_keeps_page_numbers() {
        let long = "The device operates between 0 and 40 degrees Celsius. ".repeat(60);
        let pages = vec![
            String::new(),
            long.clone(),
            "Short but valid page text here.".to_string(),
        ];
        let chunks = split_pages(&pages, 800, 120).unwrap();
        assert!(chunks.len() >= 4);
        assert!(chunks.iter().all(|c| c.page == 2 || c.page == 3));
        assert!(chunks.iter().all(|c| c.content.chars().count() <= 800));
        let positions: Vec<i32> = chunks.iter().map(|c| c.position).collect();
        assert_eq!(positions, (0..chunks.len() as i32).collect::<Vec<_>>());
    }

    #[test]
    fn size_and_overlap_come_from_the_arguments() {
        let text = (0..400).map(|i| format!("word{i} ")).collect::<String>();
        let small = split_pages(std::slice::from_ref(&text), 300, 50).unwrap();
        let large = split_pages(std::slice::from_ref(&text), 1200, 50).unwrap();
        assert!(small.len() > large.len());
        assert!(small.iter().all(|c| c.content.chars().count() <= 300));
        // neighbours share text: the last words of a chunk reappear at the start of the next
        let tail: Vec<&str> = small[0].content.split_whitespace().rev().take(2).collect();
        assert!(
            tail.iter().all(|w| small[1].content.contains(w)),
            "overlap missing"
        );
    }

    #[test]
    fn invalid_overlap_is_an_error() {
        assert!(split_pages(&["text text text text".into()], 100, 100).is_err());
        assert!(split_pages(&["text text text text".into()], 0, 0).is_err());
    }

    #[test]
    fn content_hash_is_stable_and_sensitive() {
        let h = content_hash("a.pdf", 3, "hello");
        assert_eq!(h.len(), 64);
        assert_eq!(h, content_hash("a.pdf", 3, "hello"));
        assert_ne!(h, content_hash("a.pdf", 4, "hello"), "page matters");
        assert_ne!(h, content_hash("b.pdf", 3, "hello"), "file matters");
        assert_ne!(h, content_hash("a.pdf", 3, "hello!"), "content matters");
        // independent SHA-256 of "a.pdf|3|hello"; migration 0002 backfills with the same formula
        assert_eq!(
            h,
            "dedf2887603caa69895951c825a7a1442c5c3af4210ca2bd54372e3510ffd7a3"
        );
    }

    #[test]
    fn garbled_text_is_detected_and_dropped() {
        assert!(is_garbled(
            "&UNCTIONS\u{e6}OF\u{e6}THE\u{e6}BUTTONS\u{e6}SELECT"
        ));
        assert!(is_garbled("%.',)3( $!4) -%.5 ,%$ ) '\" # % & ( )"));
        assert!(!is_garbled(
            "Allows you to restore default values of all channels (128)."
        ));
        assert!(!is_garbled(
            "Massima temperatura ambiente \u{2022} Maximum ambient temperature"
        ));
        let pages = vec![format!(
            "{} and a readable sentence about the lamp housing here.",
            "x\u{e6}y\u{e6}z\u{e6}w ".repeat(20)
        )];
        assert!(split_pages(&pages, 800, 120).unwrap().is_empty());
    }

    #[test]
    fn encoding_broken_is_narrower_than_garbled() {
        assert!(encoding_broken("a\u{e6}b\u{e6}c\u{e6}d"));
        assert!(
            !encoding_broken("% $ # @ ! ~ ^ & * ( ) + = { } | < >"),
            "symbol-heavy but not an encoding bug"
        );
        assert!(is_garbled("% $ # @ ! ~ ^ & * ( ) + = { } | < >"));
        assert!(!encoding_broken("Normal readable text."));
    }

    #[test]
    fn empty_and_blank_pages_give_no_chunks() {
        assert!(split_pages(&[], 800, 120).unwrap().is_empty());
        assert!(
            split_pages(&["   \n  ".to_string()], 800, 120)
                .unwrap()
                .is_empty()
        );
    }
}
