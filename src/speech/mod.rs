//! Speech mode: audio in -> STT (whisper) -> agent -> TTS (piper) -> audio out.

pub mod audio;
pub mod models;
pub mod stt;
pub mod tts;

use crate::lang::Lang;
use std::sync::Arc;
use stt::{Doubt, SttEngine, SttGate, Transcript};
use tts::TtsEngine;

/// Why audio did not reach the LLM. None of these calls the LLM.
#[derive(Debug, PartialEq)]
pub enum Heard {
    /// Clear speech with a transcript.
    Speech(Transcript),
    /// No audible signal (silence / 0 s).
    Silent,
    /// Audio was there but not understandable (noise, cut off).
    Unclear(Transcript, Doubt),
}

#[derive(Debug, thiserror::Error)]
pub enum SpeechError {
    /// The upload was refused (format, duration); no engine ran.
    #[error("{}", .0.message)]
    Invalid(audio::AudioError),
    #[error("speech engine failed: {0}")]
    Engine(String),
}

pub struct SpeechEngine {
    pub stt: Arc<dyn SttEngine>,
    /// Voice used when there is none for the reply language.
    pub tts: Arc<dyn TtsEngine>,
    /// Voices by reply language.
    pub voices: Vec<(Lang, Arc<dyn TtsEngine>)>,
    pub gate: SttGate,
    /// STT/TTS are CPU-bound: at most this many run at once.
    pub permits: Arc<tokio::sync::Semaphore>,
}

impl SpeechEngine {
    pub fn new(stt: Arc<dyn SttEngine>, tts: Arc<dyn TtsEngine>, concurrency: usize) -> Self {
        Self {
            stt,
            tts,
            voices: Vec::new(),
            gate: SttGate::default(),
            permits: Arc::new(tokio::sync::Semaphore::new(concurrency.max(1))),
        }
    }

    pub fn with_voice(mut self, lang: Lang, tts: Arc<dyn TtsEngine>) -> Self {
        self.voices.push((lang, tts));
        self
    }

    pub fn with_gate(mut self, gate: SttGate) -> Self {
        self.gate = gate;
        self
    }

    /// Decode, gate (silence, unclear) and transcribe an uploaded WAV.
    pub async fn listen(&self, wav: Vec<u8>) -> Result<Heard, SpeechError> {
        let pcm = audio::parse_wav(&wav).map_err(|e| {
            // Diagnosis without content: size, whether it looks like a WAV, and why it was refused.
            tracing::warn!(
                stage = "audio",
                rejected = e.kind.code(),
                bytes = wav.len(),
                riff_header = wav.starts_with(b"RIFF"),
                "audio refused"
            );
            SpeechError::Invalid(e)
        })?;
        tracing::info!(
            stage = "audio",
            bytes = wav.len(),
            seconds = pcm.seconds,
            "audio received"
        );
        if audio::is_silent(&pcm.samples) {
            return Ok(Heard::Silent);
        }
        let _permit = self
            .permits
            .acquire()
            .await
            .map_err(|e| SpeechError::Engine(e.to_string()))?;
        let stt = self.stt.clone();
        let samples = pcm.samples;
        let t = tokio::task::spawn_blocking(move || stt.transcribe(&samples))
            .await
            .map_err(|e| SpeechError::Engine(e.to_string()))?
            .map_err(|e| SpeechError::Engine(e.to_string()))?;
        Ok(match stt::doubt(&t, &self.gate) {
            Some(why) => Heard::Unclear(t, why),
            None => Heard::Speech(t),
        })
    }

    /// Synthesize a reply into WAV bytes with the voice for `lang`.
    pub async fn speak(&self, reply: &str, lang: Lang) -> Result<Vec<u8>, SpeechError> {
        let text = tts::clean_for_speech(reply);
        if text.is_empty() {
            return Err(SpeechError::Engine("nothing to speak".into()));
        }
        let _permit = self
            .permits
            .acquire()
            .await
            .map_err(|e| SpeechError::Engine(e.to_string()))?;
        let tts = self
            .voices
            .iter()
            .find(|(l, _)| *l == lang)
            .map(|(_, t)| t.clone())
            .unwrap_or_else(|| self.tts.clone());
        tokio::task::spawn_blocking(move || tts.synthesize(&text))
            .await
            .map_err(|e| SpeechError::Engine(e.to_string()))?
            .map_err(|e| SpeechError::Engine(e.to_string()))
    }
}

pub fn unclear_message(lang: crate::lang::Lang) -> &'static str {
    match lang {
        crate::lang::Lang::En => "I couldn't understand that audio. Please repeat your question.",
        crate::lang::Lang::Id => {
            "Saya tidak dapat memahami audio itu. Mohon ulangi pertanyaan Anda."
        }
    }
}

pub fn silent_message(lang: crate::lang::Lang) -> &'static str {
    match lang {
        crate::lang::Lang::En => {
            "I couldn't hear anything. Please check your microphone and try again."
        }
        crate::lang::Lang::Id => {
            "Saya tidak mendengar apa pun. Periksa mikrofon Anda lalu coba lagi."
        }
    }
}
