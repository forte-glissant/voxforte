//! Model files are baked into the image at MODELS_DIR (read-only at runtime; decision D15). If any are missing
//! (local development) they are downloaded on start. Derived files are written to CACHE_DIR, never to MODELS_DIR.

use super::{
    SpeechEngine,
    stt::{SttGate, WhisperStt},
    tts::PiperTts,
};
use crate::lang::Lang;
use anyhow::Context;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const WHISPER_FILE: &str = "ggml-base-q5_1.bin";

/// A Piper voice: model + config, and the language of the replies it speaks.
pub struct Voice {
    pub lang: Lang,
    pub model: &'static str,
    pub config: &'static str,
    /// Config actually passed to Piper (see `patch_voice_config`).
    pub patched: &'static str,
    model_url: &'static str,
    config_url: &'static str,
}

/// The first voice is the default (English, as the UI); Indonesian answers use the Indonesian voice (D9).
pub const VOICES: [Voice; 2] = [
    Voice {
        lang: Lang::En,
        model: "en_US-lessac-medium.onnx",
        config: "en_US-lessac-medium.onnx.json",
        patched: "en_US-lessac-medium.piper.json",
        model_url: "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx",
        config_url: "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json",
    },
    Voice {
        lang: Lang::Id,
        model: "id_ID-news_tts-medium.onnx",
        config: "id_ID-news_tts-medium.onnx.json",
        patched: "id_ID-news_tts-medium.piper.json",
        model_url: "https://huggingface.co/rhasspy/piper-voices/resolve/main/id/id_ID/news_tts/medium/id_ID-news_tts-medium.onnx",
        config_url: "https://huggingface.co/rhasspy/piper-voices/resolve/main/id/id_ID/news_tts/medium/id_ID-news_tts-medium.onnx.json",
    },
];

const WHISPER_URL: &str = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base-q5_1.bin";

/// The Piper binary rejects phoneme-map keys longer than one codepoint (the diphthongs
/// `aɪ aʊ ɔɪ eɪ oʊ` of this voice). Without them it falls back to the two single phonemes.
pub fn patch_voice_config(json: &str) -> anyhow::Result<String> {
    let mut v: serde_json::Value =
        serde_json::from_str(json).context("voice config is not JSON")?;
    let map = v
        .get_mut("phoneme_id_map")
        .and_then(|m| m.as_object_mut())
        .context("voice config has no phoneme_id_map")?;
    map.retain(|k, _| k.chars().count() == 1);
    Ok(serde_json::to_string(&v)?)
}

pub fn piper_bin(models_dir: &Path) -> PathBuf {
    if let Some(p) = std::env::var_os("PIPER_BIN") {
        return p.into();
    }
    let local = models_dir.join("piper/piper");
    if local.exists() {
        local
    } else {
        "piper".into()
    }
}

/// What is missing in `dir` (empty = ready to load). `scripts/fetch_models.sh` fetches (and verifies) the same files.
pub fn missing_files(dir: &Path) -> Vec<&'static str> {
    std::iter::once(WHISPER_FILE)
        .chain(VOICES.iter().flat_map(|v| [v.model, v.config]))
        .filter(|f| !dir.join(f).exists())
        .collect()
}

async fn download(http: &reqwest::Client, url: &str, dest: &Path) -> anyhow::Result<()> {
    use futures::StreamExt;
    use tokio::io::AsyncWriteExt;
    let resp = http.get(url).send().await?.error_for_status()?;
    let tmp = dest.with_extension("part");
    let mut file = tokio::fs::File::create(&tmp).await?;
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        file.write_all(&chunk?).await?;
    }
    file.flush().await?;
    tokio::fs::rename(&tmp, dest).await?;
    Ok(())
}

/// Download whatever is missing. Safe to call on every start.
pub async fn ensure_models(dir: &Path) -> anyhow::Result<()> {
    tokio::fs::create_dir_all(dir).await?;
    let http = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(900))
        .build()?;
    let mut urls = vec![(
        WHISPER_FILE,
        std::env::var("WHISPER_MODEL_URL").unwrap_or_else(|_| WHISPER_URL.into()),
    )];
    for v in &VOICES {
        urls.push((v.model, v.model_url.to_string()));
        urls.push((v.config, v.config_url.to_string()));
    }
    for (file, url) in urls {
        let dest = dir.join(file);
        if !dest.exists() {
            tracing::info!(file, "downloading model");
            download(&http, &url, &dest)
                .await
                .with_context(|| format!("downloading {file}"))?;
        }
    }
    Ok(())
}

/// Load whisper and prepare piper. Blocking (loads a ~150 MB model).
pub fn load_engine(
    dir: &Path,
    cache_dir: &Path,
    language: &str,
    concurrency: usize,
    gate: SttGate,
) -> anyhow::Result<SpeechEngine> {
    let missing = missing_files(dir);
    anyhow::ensure!(missing.is_empty(), "missing model files: {missing:?}");
    // The models directory is read-only in the image; derived files go to the cache dir.
    std::fs::create_dir_all(cache_dir)
        .with_context(|| format!("creating cache dir {}", cache_dir.display()))?;
    let bin = piper_bin(dir);
    let stt = WhisperStt::load(&dir.join(WHISPER_FILE), language)?;
    let mut voices = VOICES
        .iter()
        .map(|v| -> anyhow::Result<(Lang, Arc<PiperTts>)> {
            let patched = cache_dir.join(v.patched);
            let original = std::fs::read_to_string(dir.join(v.config))?;
            std::fs::write(&patched, patch_voice_config(&original)?)?;
            let tts = PiperTts {
                bin: bin.clone(),
                model: dir.join(v.model),
                config: patched,
            };
            Ok((v.lang, Arc::new(tts)))
        });
    let (_, default) = voices.next().expect("at least one voice")?;
    let mut engine = SpeechEngine::new(Arc::new(stt), default.clone(), concurrency).with_gate(gate);
    engine = engine.with_voice(VOICES[0].lang, default);
    for v in voices {
        let (lang, tts) = v?;
        engine = engine.with_voice(lang, tts);
    }
    Ok(engine)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patch_removes_only_multi_codepoint_phonemes() {
        let src = r#"{"audio":{"sample_rate":22050},"phoneme_id_map":{"a":[14],"ɪ":[74],"aɪ":[161],"oʊ":[165]}}"#;
        let out: serde_json::Value =
            serde_json::from_str(&patch_voice_config(src).unwrap()).unwrap();
        let m = out["phoneme_id_map"].as_object().unwrap();
        assert_eq!(m.len(), 2);
        assert!(m.contains_key("a") && m.contains_key("ɪ"));
        assert_eq!(out["audio"]["sample_rate"], 22050);
    }

    #[test]
    fn patch_rejects_bad_config() {
        assert!(patch_voice_config("nope").is_err());
        assert!(patch_voice_config("{}").is_err());
    }

    #[test]
    fn reports_missing_model_files() {
        let d = std::env::temp_dir().join(format!("vox-models-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&d).unwrap();
        assert_eq!(missing_files(&d).len(), 5);
        std::fs::write(d.join(WHISPER_FILE), b"x").unwrap();
        assert_eq!(missing_files(&d).len(), 4);
        std::fs::remove_dir_all(d).ok();
    }
}
