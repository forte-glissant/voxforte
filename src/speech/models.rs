//! Model files live outside the image (decision D6): mounted at MODELS_DIR or downloaded on first start.

use super::{SpeechEngine, stt::WhisperStt, tts::PiperTts};
use anyhow::Context;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const WHISPER_FILE: &str = "ggml-base.bin";
pub const VOICE_FILE: &str = "id_ID-news_tts-medium.onnx";
pub const VOICE_CONFIG_FILE: &str = "id_ID-news_tts-medium.onnx.json";
/// Config actually passed to Piper (see `patch_voice_config`).
pub const VOICE_PATCHED_FILE: &str = "id_ID-news_tts-medium.piper.json";

const WHISPER_URL: &str = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin";
const VOICE_URL: &str = "https://huggingface.co/rhasspy/piper-voices/resolve/main/id/id_ID/news_tts/medium/id_ID-news_tts-medium.onnx";
const VOICE_CONFIG_URL: &str = "https://huggingface.co/rhasspy/piper-voices/resolve/main/id/id_ID/news_tts/medium/id_ID-news_tts-medium.onnx.json";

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

/// What is missing in `dir` (empty = ready to load).
pub fn missing_files(dir: &Path) -> Vec<&'static str> {
    [WHISPER_FILE, VOICE_FILE, VOICE_CONFIG_FILE]
        .into_iter()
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
    let urls = [
        (
            WHISPER_FILE,
            std::env::var("WHISPER_MODEL_URL").unwrap_or_else(|_| WHISPER_URL.into()),
        ),
        (
            VOICE_FILE,
            std::env::var("PIPER_VOICE_URL").unwrap_or_else(|_| VOICE_URL.into()),
        ),
        (
            VOICE_CONFIG_FILE,
            std::env::var("PIPER_VOICE_CONFIG_URL").unwrap_or_else(|_| VOICE_CONFIG_URL.into()),
        ),
    ];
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
pub fn load_engine(dir: &Path, language: &str, concurrency: usize) -> anyhow::Result<SpeechEngine> {
    let missing = missing_files(dir);
    anyhow::ensure!(missing.is_empty(), "missing model files: {missing:?}");
    let patched = dir.join(VOICE_PATCHED_FILE);
    let original = std::fs::read_to_string(dir.join(VOICE_CONFIG_FILE))?;
    std::fs::write(&patched, patch_voice_config(&original)?)?;
    let bin = piper_bin(dir);
    let stt = WhisperStt::load(&dir.join(WHISPER_FILE), language)?;
    let tts = PiperTts {
        bin,
        model: dir.join(VOICE_FILE),
        config: patched,
    };
    Ok(SpeechEngine::new(Arc::new(stt), Arc::new(tts), concurrency))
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
        assert_eq!(missing_files(&d).len(), 3);
        std::fs::write(d.join(WHISPER_FILE), b"x").unwrap();
        assert_eq!(missing_files(&d).len(), 2);
        std::fs::remove_dir_all(d).ok();
    }
}
