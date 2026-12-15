//! Speech mode: audio in -> STT (whisper) -> agent -> TTS (piper) -> audio out.

pub mod audio;
pub mod models;
pub mod stt;
pub mod tts;

use std::sync::Arc;
use stt::{SttEngine, Transcript};
use tts::TtsEngine;

/// Why audio did not reach the LLM. None of these calls the LLM.
#[derive(Debug, PartialEq)]
pub enum Heard {
    /// Clear speech with a transcript.
    Speech(Transcript),
    /// No audible signal (silence / 0 s).
    Silent,
    /// Audio was there but not understandable (noise, cut off).
    Unclear(Transcript),
}

#[derive(Debug, thiserror::Error)]
pub enum SpeechError {
    #[error("{0}")]
    Invalid(String),
    #[error("speech engine failed: {0}")]
    Engine(String),
}

pub struct SpeechEngine {
    pub stt: Arc<dyn SttEngine>,
    pub tts: Arc<dyn TtsEngine>,
    /// STT/TTS are CPU-bound: at most this many run at once.
    pub permits: Arc<tokio::sync::Semaphore>,
}

impl SpeechEngine {
    pub fn new(stt: Arc<dyn SttEngine>, tts: Arc<dyn TtsEngine>, concurrency: usize) -> Self {
        Self {
            stt,
            tts,
            permits: Arc::new(tokio::sync::Semaphore::new(concurrency.max(1))),
        }
    }

    /// Decode, gate (silence, unclear) and transcribe an uploaded WAV.
    pub async fn listen(&self, wav: Vec<u8>) -> Result<Heard, SpeechError> {
        let pcm = audio::parse_wav(&wav).map_err(|e| SpeechError::Invalid(e.to_string()))?;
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
        Ok(if stt::is_unclear(&t) {
            Heard::Unclear(t)
        } else {
            Heard::Speech(t)
        })
    }

    /// Synthesize a reply into WAV bytes.
    pub async fn speak(&self, reply: &str) -> Result<Vec<u8>, SpeechError> {
        let text = tts::clean_for_speech(reply);
        if text.is_empty() {
            return Err(SpeechError::Invalid("nothing to speak".into()));
        }
        let _permit = self
            .permits
            .acquire()
            .await
            .map_err(|e| SpeechError::Engine(e.to_string()))?;
        let tts = self.tts.clone();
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
