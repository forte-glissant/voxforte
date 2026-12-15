//! PDF text extraction, one string per page.
//!
//! `pdftotext` (poppler) is the primary extractor: on our manuals it is the more complete one.
//! `pdf-extract` is used page by page only where poppler output is garbled (broken font
//! encodings, e.g. spaces coming out as `æ`), and as a last resort when poppler fails.

use super::chunk::{encoding_broken, is_garbled};
use anyhow::{Context, bail};
use std::path::{Path, PathBuf};
use tokio::process::Command;

/// Pages are separated by form feed in `pdftotext` output.
pub fn split_form_feed(raw: &str) -> Vec<String> {
    let mut pages: Vec<String> = raw.split('\x0c').map(str::to_string).collect();
    if pages.last().is_some_and(|p| p.trim().is_empty()) {
        pages.pop();
    }
    pages
}

async fn poppler_pages(path: &Path) -> anyhow::Result<Vec<String>> {
    let out = Command::new("pdftotext")
        .arg("-layout")
        .arg(path)
        .arg("-")
        .output()
        .await
        .context("running pdftotext (is poppler-utils installed?)")?;
    if !out.status.success() {
        bail!("pdftotext failed with {}", out.status);
    }
    Ok(split_form_feed(&String::from_utf8_lossy(&out.stdout)))
}

/// `pdf-extract` can panic on unusual fonts; contain that to this call.
async fn rust_pages(path: PathBuf) -> anyhow::Result<Vec<String>> {
    tokio::task::spawn_blocking(move || {
        std::panic::catch_unwind(|| pdf_extract::extract_text_by_pages(&path))
            .map_err(|_| anyhow::anyhow!("pdf-extract panicked"))?
            .map_err(|e| anyhow::anyhow!("pdf-extract failed: {e}"))
    })
    .await?
}

/// Replace pages of `primary` with a broken encoding with the same page from `alternative`, when that one is clean.
/// Returns how many pages were replaced.
pub fn repair_garbled(primary: &mut [String], alternative: &[String]) -> usize {
    if primary.len() != alternative.len() {
        return 0; // page numbers would not line up
    }
    let mut n = 0;
    for (p, a) in primary.iter_mut().zip(alternative) {
        if encoding_broken(p) && !a.trim().is_empty() && !is_garbled(a) {
            *p = a.clone();
            n += 1;
        }
    }
    n
}

pub async fn extract_pages(path: &Path) -> anyhow::Result<Vec<String>> {
    let mut pages = match poppler_pages(path).await {
        Ok(p) if p.iter().any(|x| !x.trim().is_empty()) => p,
        _ => {
            // Poppler failed or found no text: give pdf-extract a chance before giving up.
            let alt = rust_pages(path.to_path_buf())
                .await
                .context("no extractable text")?;
            anyhow::ensure!(
                alt.iter().any(|x| !x.trim().is_empty()),
                "no extractable text"
            );
            return Ok(alt);
        }
    };
    if pages.iter().any(|p| encoding_broken(p)) {
        match rust_pages(path.to_path_buf()).await {
            Ok(alt) => {
                let fixed = repair_garbled(&mut pages, &alt);
                tracing::info!(file = %path.display(), pages_repaired = fixed, "garbled pages re-extracted with pdf-extract");
            }
            Err(e) => {
                tracing::warn!(file = %path.display(), error = %e, "pdf-extract fallback failed")
            }
        }
    }
    Ok(pages)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_pages_on_form_feed() {
        let pages = split_form_feed("one\x0ctwo\x0cthree\x0c");
        assert_eq!(pages, vec!["one", "two", "three"]);
    }

    #[test]
    fn repair_replaces_only_garbled_pages_when_alternative_is_clean() {
        let garbled = "F\u{e6}U\u{e6}N\u{e6}C\u{e6}T\u{e6}I\u{e6}O\u{e6}N\u{e6}S".to_string();
        let mut primary = vec![
            "Clean page one with enough readable words.".to_string(),
            garbled.clone(),
            garbled.clone(),
        ];
        let alt = vec![
            "ALT one".to_string(),
            "Functions of the buttons, readable text here.".to_string(),
            garbled.clone(), // alternative also broken: keep primary
        ];
        assert_eq!(repair_garbled(&mut primary, &alt), 1);
        assert!(primary[0].starts_with("Clean page one"));
        assert!(primary[1].starts_with("Functions"));
        assert_eq!(primary[2], garbled);
    }

    #[test]
    fn repair_does_nothing_when_page_counts_differ() {
        let mut primary = vec!["a\u{e6}b\u{e6}c\u{e6}d".to_string()];
        assert_eq!(repair_garbled(&mut primary, &["x".into(), "y".into()]), 0);
    }

    #[tokio::test]
    async fn corrupt_pdf_is_an_error_not_a_panic() {
        let dir = std::env::temp_dir().join(format!("vox-pdf-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("bad.pdf");
        std::fs::write(&f, b"not a pdf").unwrap();
        assert!(extract_pages(&f).await.is_err());
        std::fs::remove_dir_all(dir).ok();
    }
}
