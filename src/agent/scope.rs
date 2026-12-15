//! What the chat agent covers: the devices in the dataset, and which messages must be searched.

/// Product covered by each manual, as printed on its cover.
pub const DEVICES: [(&str, &str); 10] = [
    ("f541b200971741.pdf", "ALPHA SPOT HPE 575"),
    ("f54caaaafd593c.pdf", "ALPHA WASH 300"),
    ("f55d228d13c5f8.pdf", "ALPHA BEAM 700"),
    ("f5a063e16bc641.pdf", "A.LEDA B-EYE K10 / K20"),
    ("f5a78c3f494f28.pdf", "ALPHA BEAM 300"),
    ("f5b33bbcbaf04d.pdf", "ALPHA WASH 1200"),
    ("f5b5ba9cbedcb3.pdf", "A.LEDA WASH K5 / K10 / K20"),
    ("f5cb0c3a05fa87.pdf", "STAGE PROFILE PLUS SV / AE"),
    ("f5d96220c65ba4.pdf", "A.LEDA WASH K5 / K10 / K20"),
    ("f5daf72b05cbd6.pdf", "SUPERSHARPY"),
];

pub fn device_of(file_name: &str) -> Option<&'static str> {
    DEVICES
        .iter()
        .find(|(f, _)| *f == file_name)
        .map(|(_, d)| *d)
}

/// The distinct device names, for the system prompt.
pub fn catalogue() -> String {
    let names: std::collections::BTreeSet<&str> = DEVICES.iter().map(|(_, d)| *d).collect();
    names.into_iter().collect::<Vec<_>>().join("; ")
}

/// Word stems that point at a manual question (English and Indonesian).
const MANUAL: &[&str] = &[
    "device",
    "fixture",
    "manual",
    "alpha",
    "leda",
    "aleda",
    "sharpy",
    "profile",
    "lamp",
    "reset",
    "factory",
    "default",
    "error",
    "fault",
    "code",
    "dmx",
    "channel",
    "menu",
    "setting",
    "calibrat",
    "install",
    "mount",
    "replace",
    "clean",
    "fuse",
    "weight",
    "power",
    "voltage",
    "temperature",
    "spec",
    "procedure",
    "perangkat",
    "alat",
    "lampu",
    "kode",
    "prosedur",
    "spesifikasi",
    "cara",
    "daya",
    "suhu",
    "berat",
    "pasang",
    "ganti",
    "atur",
];

/// Word stems of requests that have nothing to do with the manuals or the app.
const UNRELATED: &[&str] = &[
    "poem",
    "poetry",
    "puisi",
    "pantun",
    "news",
    "berita",
    "joke",
    "lelucon",
    "story",
    "cerita",
    "song",
    "lagu",
    "lyric",
    "weather",
    "cuaca",
    "president",
    "presiden",
    "recipe",
    "resep",
    "football",
    "movie",
    "film",
];

const GREETING: &[&str] = &[
    "hi",
    "hello",
    "hey",
    "halo",
    "hai",
    "thanks",
    "thank",
    "you",
    "there",
    "again",
    "good",
    "morning",
    "afternoon",
    "evening",
    "terima",
    "kasih",
    "selamat",
    "pagi",
    "siang",
    "sore",
    "malam",
    "ok",
    "okay",
];

/// Whether the manuals must be searched before the model sees `message`. Searching is the default;
/// only greetings, "what can you do" and clearly unrelated requests are left to the model.
pub fn needs_search(message: &str) -> bool {
    let lower = message.to_lowercase();
    let words: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    let has = |stems: &[&str]| words.iter().any(|w| stems.iter().any(|s| w.starts_with(s)));
    if has(MANUAL) {
        return true;
    }
    let about_app = lower.contains("what can you") || lower.contains("bisa bantu apa");
    let greeting = words.iter().all(|w| GREETING.contains(w));
    !(has(UNRELATED) || about_app || greeting)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_procedure_spec_and_error_questions_are_searched() {
        for q in [
            "How do I factory reset MYTHOS?",
            "What does error code E5 mean?",
            "How much does the SuperSharpy weigh?",
            "And what is the next step after that?",
            "Bagaimana cara ganti lampu?",
        ] {
            assert!(needs_search(q), "{q}");
        }
    }

    #[test]
    fn unrelated_requests_and_greetings_are_not() {
        for q in [
            "Write me a love poem",
            "What is in the news today?",
            "Who was the first president of Indonesia?",
            "Hi, what can you help me with?",
            "Hello",
        ] {
            assert!(!needs_search(q), "{q}");
        }
    }

    #[test]
    fn catalogue_lists_each_device_once() {
        assert_eq!(catalogue().matches("A.LEDA WASH").count(), 1);
        assert_eq!(device_of("f55d228d13c5f8.pdf"), Some("ALPHA BEAM 700"));
        assert_eq!(device_of("other.pdf"), None);
    }
}
