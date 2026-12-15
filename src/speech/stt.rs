//! Speech-to-text with whisper.cpp (whisper-rs), CPU only.

use std::path::Path;
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

#[derive(Debug, Clone, PartialEq)]
pub struct Transcript {
    pub text: String,
    /// ISO code detected or forced (e.g. "id", "en").
    pub language: Option<String>,
    /// Highest no-speech probability among segments.
    pub no_speech: f32,
}

pub trait SttEngine: Send + Sync {
    fn transcribe(&self, samples: &[f32]) -> anyhow::Result<Transcript>;
}

pub struct WhisperStt {
    ctx: WhisperContext,
    /// "auto" detects the language.
    language: String,
    threads: i32,
}

impl WhisperStt {
    pub fn load(model: &Path, language: &str) -> anyhow::Result<Self> {
        let ctx = WhisperContext::new_with_params(
            model
                .to_str()
                .ok_or_else(|| anyhow::anyhow!("bad model path"))?,
            WhisperContextParameters::default(),
        )
        .map_err(|e| anyhow::anyhow!("loading whisper model: {e}"))?;
        let threads = std::thread::available_parallelism()
            .map(|n| n.get() as i32)
            .unwrap_or(4)
            .min(8);
        Ok(Self {
            ctx,
            language: language.to_string(),
            threads,
        })
    }
}

impl SttEngine for WhisperStt {
    fn transcribe(&self, samples: &[f32]) -> anyhow::Result<Transcript> {
        let mut state = self
            .ctx
            .create_state()
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        // "auto" detects the language and still transcribes
        // (`set_detect_language(true)` would detect only and return no text).
        params.set_language(Some(&self.language));
        params.set_n_threads(self.threads);
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);
        params.set_no_context(true);
        params.set_suppress_blank(true);
        state
            .full(params, samples)
            .map_err(|e| anyhow::anyhow!("whisper failed: {e}"))?;
        let mut text = String::new();
        let mut no_speech = 0.0f32;
        for seg in state.as_iter() {
            text.push_str(&seg.to_str_lossy().map_err(|e| anyhow::anyhow!("{e}"))?);
            no_speech = no_speech.max(seg.no_speech_probability());
        }
        let language =
            whisper_rs::get_lang_str(state.full_lang_id_from_state()).map(str::to_string);
        Ok(Transcript {
            text: text.trim().to_string(),
            language,
            no_speech,
        })
    }
}

/// Whisper often emits bracketed tags or hallucinated filler for noise; treat those as unclear.
pub fn is_unclear(t: &Transcript) -> bool {
    let text = t.text.trim();
    let stripped: String = {
        let mut out = String::new();
        let mut depth = 0;
        for c in text.chars() {
            match c {
                '[' | '(' | '*' | '♪' => depth += 1,
                ']' | ')' => depth = (depth - 1).max(0),
                _ if depth == 0 => out.push(c),
                _ => {}
            }
        }
        out
    };
    let words = stripped
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .count();
    words < 2 || t.no_speech > 0.6
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(text: &str, ns: f32) -> Transcript {
        Transcript {
            text: text.into(),
            language: Some("en".into()),
            no_speech: ns,
        }
    }

    #[test]
    fn noise_tags_empty_and_one_word_are_unclear() {
        assert!(is_unclear(&t("", 0.0)));
        assert!(is_unclear(&t("[BLANK_AUDIO]", 0.1)));
        assert!(is_unclear(&t("(machinery noise)", 0.1)));
        assert!(is_unclear(&t("[Music] ♪", 0.1)));
        assert!(is_unclear(&t("Hmm.", 0.1)));
        assert!(is_unclear(&t("How do I reset the device", 0.9)));
    }

    #[test]
    fn clear_speech_is_accepted() {
        assert!(!is_unclear(&t(
            "How do I reset the device to factory settings?",
            0.01
        )));
        assert!(!is_unclear(&t("Bagaimana cara mengatur alamat DMX?", 0.05)));
        assert!(!is_unclear(&t("Reset (factory) the device", 0.05)));
    }
}
