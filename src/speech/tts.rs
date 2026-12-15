//! Text-to-speech with the Piper binary run as a separate process (decision D9).

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

pub trait TtsEngine: Send + Sync {
    /// Returns a WAV file.
    fn synthesize(&self, text: &str) -> anyhow::Result<Vec<u8>>;
}

pub struct PiperTts {
    pub bin: PathBuf,
    pub model: PathBuf,
    pub config: PathBuf,
}

impl TtsEngine for PiperTts {
    fn synthesize(&self, text: &str) -> anyhow::Result<Vec<u8>> {
        let out = std::env::temp_dir().join(format!("voxforte-tts-{}.wav", uuid::Uuid::new_v4()));
        let mut child = Command::new(&self.bin)
            .arg("--model")
            .arg(&self.model)
            .arg("--config")
            .arg(&self.config)
            .arg("--output_file")
            .arg(&out)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| anyhow::anyhow!("starting piper: {e}"))?;
        child
            .stdin
            .take()
            .expect("piped stdin")
            .write_all(text.as_bytes())?;
        let status = child.wait()?;
        let wav = std::fs::read(&out);
        let _ = std::fs::remove_file(&out);
        anyhow::ensure!(status.success(), "piper exited with {status}");
        Ok(wav?)
    }
}

/// Remove what should not be read aloud: citations, markdown, URLs, list bullets.
pub fn clean_for_speech(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut depth = 0usize;
    for c in text.chars() {
        match c {
            '[' => depth += 1,
            ']' if depth > 0 => depth -= 1,
            _ if depth > 0 => {}
            '*' | '`' | '#' | '_' | '>' | '|' => {}
            '\n' | '\r' | '\t' => out.push(' '),
            _ => out.push(c),
        }
    }
    let words: Vec<&str> = out
        .split_whitespace()
        .filter(|w| !w.starts_with("http://") && !w.starts_with("https://"))
        .filter(|w| *w != "-" && *w != "•")
        .collect();
    words.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_citations_markdown_and_urls() {
        let s = clean_for_speech(
            "**Hold** the power button for 10 s [f55d228d13c5f8.pdf page 22].\n- Then release.\nSee https://x.io/a now",
        );
        assert_eq!(s, "Hold the power button for 10 s . Then release. See now");
        assert!(!s.contains('[') && !s.contains('*') && !s.contains("http"));
    }

    #[test]
    fn empty_after_cleaning() {
        assert_eq!(clean_for_speech("[only a citation page 3]"), "");
    }
}
