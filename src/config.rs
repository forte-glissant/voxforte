//! Runtime configuration. Every secret comes from the environment only.

use std::env;
use std::path::PathBuf;

#[derive(Clone)]
pub struct Config {
    pub port: u16,
    pub database_url: Option<String>,
    pub anthropic_api_key: Option<String>,
    pub voyage_api_key: Option<String>,
    pub voyage_base_url: String,
    pub chat_model: String,
    pub manuals_dir: PathBuf,
    pub models_dir: PathBuf,
    /// Writable scratch for derived files (patched voice configs). Models themselves are read-only.
    pub cache_dir: PathBuf,
    pub ingest_on_start: bool,
    /// Minimum cosine similarity of the best chunk (RAG_MIN_SCORE); below it the assistant abstains.
    pub min_similarity: f64,
    pub top_k: usize,
    pub voyage_model: String,
    pub chunk_size: usize,
    pub chunk_overlap: usize,
    pub max_input_chars: usize,
    pub history_messages: i64,
    /// Hard limit for one LLM turn (seconds); LLM_TIMEOUT_SECS.
    pub llm_timeout_secs: u64,
    /// Speech: above this no-speech probability the audio is not sent to the LLM (STT_NO_SPEECH_MAX).
    pub stt_no_speech_max: f32,
    /// Speech: below this average token log-probability the transcript is not sent (STT_MIN_AVG_LOGPROB).
    pub stt_min_avg_logprob: f32,
    pub rate_limit_per_minute: usize,
}

fn var(name: &str) -> Option<String> {
    env::var(name)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

/// First non-empty variable among `names` (new name first, legacy name after).
fn var_any(names: &[&str]) -> Option<String> {
    names.iter().find_map(|n| var(n))
}

fn parse<T: std::str::FromStr>(name: &str, default: T) -> T {
    var(name).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn parse_any<T: std::str::FromStr>(names: &[&str], default: T) -> T {
    var_any(names)
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

impl Config {
    pub fn from_env() -> Self {
        Self {
            port: parse("PORT", 8000),
            database_url: var("DATABASE_URL"),
            anthropic_api_key: var("ANTHROPIC_API_KEY"),
            voyage_api_key: var("VOYAGE_API_KEY"),
            voyage_base_url: var("VOYAGE_BASE_URL")
                .unwrap_or_else(|| "https://api.voyageai.com/v1".into()),
            chat_model: var_any(&["ANTHROPIC_MODEL", "CHAT_MODEL"])
                .unwrap_or_else(|| "claude-sonnet-5-5".into()),
            manuals_dir: var("MANUALS_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|| "data/manuals".into()),
            models_dir: var("MODELS_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|| "models".into()),
            cache_dir: var("CACHE_DIR").map(PathBuf::from).unwrap_or_else(|| {
                var("MODELS_DIR")
                    .map(PathBuf::from)
                    .unwrap_or_else(|| "models".into())
                    .join("cache")
            }),
            ingest_on_start: parse("INGEST_ON_START", true),
            min_similarity: parse_any(&["RAG_MIN_SCORE", "MIN_SIMILARITY"], 0.49),
            top_k: parse_any(&["RAG_TOP_K", "TOP_K"], 5),
            voyage_model: var("VOYAGE_MODEL").unwrap_or_else(|| "voyage-3.5".into()),
            chunk_size: parse("CHUNK_SIZE", 800),
            chunk_overlap: parse("CHUNK_OVERLAP", 120),
            max_input_chars: parse("MAX_INPUT_CHARS", 4000),
            history_messages: parse("HISTORY_MESSAGES", 10),
            llm_timeout_secs: parse("LLM_TIMEOUT_SECS", 60),
            stt_no_speech_max: parse("STT_NO_SPEECH_MAX", 0.6),
            stt_min_avg_logprob: parse("STT_MIN_AVG_LOGPROB", -1.0),
            rate_limit_per_minute: parse("RATE_LIMIT_PER_MINUTE", 10),
        }
    }

    /// Names of required ENV variables that are missing (never their values).
    pub fn missing_env(&self) -> Vec<&'static str> {
        let mut m = Vec::new();
        if self.database_url.is_none() {
            m.push("DATABASE_URL");
        }
        if self.anthropic_api_key.is_none() {
            m.push("ANTHROPIC_API_KEY");
        }
        if self.voyage_api_key.is_none() {
            m.push("VOYAGE_API_KEY");
        }
        m
    }
}

impl std::fmt::Debug for Config {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Never print secrets.
        f.debug_struct("Config")
            .field("port", &self.port)
            .field("database_url", &self.database_url.as_ref().map(|_| "<set>"))
            .field(
                "anthropic_api_key",
                &self.anthropic_api_key.as_ref().map(|_| "<set>"),
            )
            .field(
                "voyage_api_key",
                &self.voyage_api_key.as_ref().map(|_| "<set>"),
            )
            .field("chat_model", &self.chat_model)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blank() -> Config {
        Config {
            port: 8000,
            database_url: None,
            anthropic_api_key: None,
            voyage_api_key: None,
            voyage_base_url: String::new(),
            chat_model: String::new(),
            manuals_dir: PathBuf::new(),
            models_dir: PathBuf::new(),
            cache_dir: PathBuf::new(),
            ingest_on_start: false,
            min_similarity: 0.49,
            top_k: 5,
            voyage_model: "voyage-3.5".into(),
            chunk_size: 800,
            chunk_overlap: 120,
            max_input_chars: 4000,
            history_messages: 10,
            llm_timeout_secs: 60,
            stt_no_speech_max: 0.6,
            stt_min_avg_logprob: -1.0,
            rate_limit_per_minute: 10,
        }
    }

    #[test]
    fn missing_env_lists_names_only() {
        let mut c = blank();
        assert_eq!(
            c.missing_env(),
            vec!["DATABASE_URL", "ANTHROPIC_API_KEY", "VOYAGE_API_KEY"]
        );
        c.anthropic_api_key = Some("sk-secret".into());
        assert!(!c.missing_env().contains(&"ANTHROPIC_API_KEY"));
    }

    #[test]
    fn debug_never_prints_secrets() {
        let mut c = blank();
        c.anthropic_api_key = Some("sk-secret-value".into());
        c.voyage_api_key = Some("pa-secret-value".into());
        c.database_url = Some("postgres://u:pw-secret@h/db".into());
        let s = format!("{c:?}");
        assert!(!s.contains("secret"));
    }
}
