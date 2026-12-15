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
    /// Mean natural-log probability of the text tokens (0 = certain; below about -1 = doubtful).
    pub avg_logprob: f32,
}

/// Thresholds that decide whether a transcript is good enough to send to the LLM.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SttGate {
    /// Above this no-speech probability the audio is treated as not speech (STT_NO_SPEECH_MAX).
    pub no_speech_max: f32,
    /// Below this average token log-probability the transcript is too uncertain (STT_MIN_AVG_LOGPROB).
    pub min_avg_logprob: f32,
}

impl Default for SttGate {
    fn default() -> Self {
        // whisper.cpp's own defaults: no_speech_thold 0.6, logprob_thold -1.0
        Self {
            no_speech_max: 0.6,
            min_avg_logprob: -1.0,
        }
    }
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
        let (mut logprob_sum, mut logprob_n) = (0.0f32, 0u32);
        let eot = self.ctx.token_eot();
        for seg in state.as_iter() {
            text.push_str(&seg.to_str_lossy().map_err(|e| anyhow::anyhow!("{e}"))?);
            no_speech = no_speech.max(seg.no_speech_probability());
            for i in 0..seg.n_tokens() {
                if let Some(tok) = seg.get_token(i) {
                    // text tokens only: ids from the end-of-text token up are special markers
                    if tok.token_id() < eot {
                        logprob_sum += tok.token_data().plog;
                        logprob_n += 1;
                    }
                }
            }
        }
        let avg_logprob = if logprob_n == 0 {
            0.0
        } else {
            logprob_sum / logprob_n as f32
        };
        let language =
            whisper_rs::get_lang_str(state.full_lang_id_from_state()).map(str::to_string);
        Ok(Transcript {
            text: text.trim().to_string(),
            language,
            no_speech,
            avg_logprob,
        })
    }
}

/// Why a transcript is not sent to the LLM (None = good enough).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Doubt {
    Empty,
    NoSpeech,
    LowConfidence,
}

/// Whisper often emits bracketed tags or hallucinated filler for noise; treat those as unclear.
/// Also unclear: high no-speech probability or a low average log-probability.
pub fn doubt(t: &Transcript, gate: &SttGate) -> Option<Doubt> {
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
    if words < 2 {
        Some(Doubt::Empty)
    } else if t.no_speech > gate.no_speech_max {
        Some(Doubt::NoSpeech)
    } else if t.avg_logprob < gate.min_avg_logprob {
        Some(Doubt::LowConfidence)
    } else {
        None
    }
}

pub fn is_unclear(t: &Transcript, gate: &SttGate) -> bool {
    doubt(t, gate).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(text: &str, ns: f32) -> Transcript {
        Transcript {
            text: text.into(),
            language: Some("en".into()),
            no_speech: ns,
            avg_logprob: -0.2,
        }
    }

    fn is_unclear(t: &Transcript) -> bool {
        super::is_unclear(t, &SttGate::default())
    }

    #[test]
    fn thresholds_come_from_the_gate() {
        let clear = t("How do I reset the device?", 0.3);
        assert_eq!(doubt(&clear, &SttGate::default()), None);
        let strict = SttGate {
            no_speech_max: 0.2,
            min_avg_logprob: -1.0,
        };
        assert_eq!(doubt(&clear, &strict), Some(Doubt::NoSpeech));
        let mut unsure = t("How do I reset the device?", 0.0);
        unsure.avg_logprob = -1.4;
        assert_eq!(
            doubt(&unsure, &SttGate::default()),
            Some(Doubt::LowConfidence)
        );
        let lenient = SttGate {
            no_speech_max: 0.6,
            min_avg_logprob: -2.0,
        };
        assert_eq!(doubt(&unsure, &lenient), None);
        assert_eq!(doubt(&t("", 0.0), &SttGate::default()), Some(Doubt::Empty));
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
