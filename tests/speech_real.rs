//! Round trip with the real models (skipped when `models/` is not populated):
//! Piper speaks a sentence, Whisper must transcribe it back. Also noise / silence handling.

use std::path::Path;
use voxforte::lang::Lang;
use voxforte::speech::{Heard, audio::tests_support, models};

fn engine() -> Option<voxforte::speech::SpeechEngine> {
    let dir = Path::new("models");
    if !models::missing_files(dir).is_empty() || !models::piper_bin(dir).exists() {
        eprintln!("SKIP: models/ not populated");
        return None;
    }
    Some(
        models::load_engine(
            dir,
            &std::env::temp_dir().join("voxforte-test-cache"),
            &std::env::var("T_LANG").unwrap_or("auto".into()),
            1,
            Default::default(),
        )
        .expect("load engine"),
    )
}

#[tokio::test]
async fn piper_speech_is_transcribed_back_by_whisper() {
    let Some(e) = engine() else { return };
    // Piper writes 22.05 kHz; the browser would send 16 kHz mono, so convert like it does
    let wav = e
        .speak(
            "Bagaimana cara mengatur ulang perangkat ke pengaturan pabrik?",
            Lang::Id,
        )
        .await
        .unwrap();
    assert!(wav.len() > 20_000);
    let wav = tests_support::to_wav_16k_mono(&wav);
    match e.listen(wav).await.unwrap() {
        Heard::Speech(t) => {
            let text = t.text.to_lowercase();
            eprintln!(
                "transcript: {text:?} lang={:?} no_speech={} avg_logprob={}",
                t.language, t.no_speech, t.avg_logprob
            );
            assert!(
                text.contains("pengaturan")
                    || text.contains("pabrik")
                    || text.contains("perangkat"),
                "got {text:?}"
            );
        }
        other => panic!("expected clear speech, got {other:?}"),
    }
}

#[tokio::test]
async fn silence_and_noise_never_reach_the_llm() {
    let Some(e) = engine() else { return };
    // 2 s of digital silence
    assert_eq!(
        e.listen(tests_support::silence_wav(2.0)).await.unwrap(),
        Heard::Silent
    );
    // 3 s of loud pseudo-random noise: must not be treated as clear speech
    let noise = tests_support::noise_wav(3.0, 0.5);
    match e.listen(noise).await.unwrap() {
        Heard::Speech(t) => panic!("noise was accepted as speech: {t:?}"),
        Heard::Silent | Heard::Unclear(..) => {}
    }
}

#[tokio::test]
async fn invalid_audio_is_an_invalid_error_not_a_panic() {
    let Some(e) = engine() else { return };
    assert!(e.listen(vec![]).await.is_err());
    assert!(e.listen(b"RIFFxxxxWAVEgarbage".to_vec()).await.is_err());
}

#[tokio::test]
async fn english_voice_speaks_english_and_whisper_hears_it() {
    let Some(e) = engine() else { return };
    let wav = e
        .speak(
            "How do I reset the fixture to factory default settings?",
            Lang::En,
        )
        .await
        .unwrap();
    let wav = tests_support::to_wav_16k_mono(&wav);
    match e.listen(wav).await.unwrap() {
        Heard::Speech(t) => {
            let text = t.text.to_lowercase();
            eprintln!(
                "transcript: {text:?} lang={:?} no_speech={} avg_logprob={}",
                t.language, t.no_speech, t.avg_logprob
            );
            assert_eq!(t.language.as_deref(), Some("en"));
            assert!(
                text.contains("reset") && text.contains("factory"),
                "got {text:?}"
            );
            assert!(
                t.avg_logprob > -1.0,
                "a clear sentence passes the default gate: {}",
                t.avg_logprob
            );
        }
        other => panic!("expected clear speech, got {other:?}"),
    }
}

/// The engine must not write into the (read-only in the image) models directory.
#[test]
fn engine_writes_derived_files_to_the_cache_dir_not_the_models_dir() {
    let dir = std::path::Path::new("models");
    if !models::missing_files(dir).is_empty() || !models::piper_bin(dir).exists() {
        eprintln!("SKIP: models/ not populated");
        return;
    }
    let cache = std::env::temp_dir().join(format!("voxforte-cache-{}", std::process::id()));
    let before: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    models::load_engine(dir, &cache, "auto", 1, Default::default()).expect("load engine");
    let after: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(before.len(), after.len(), "models dir must stay unchanged");
    assert!(cache.join("en_US-lessac-medium.piper.json").exists());
    assert!(cache.join("id_ID-news_tts-medium.piper.json").exists());
    std::fs::remove_dir_all(cache).ok();
}
