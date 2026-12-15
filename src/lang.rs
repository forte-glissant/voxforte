//! Language detection (Indonesian vs English) and fixed user-facing messages.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Lang {
    Id,
    En,
}

const ID_WORDS: &[&str] = &[
    "apa",
    "bagaimana",
    "cara",
    "yang",
    "dan",
    "di",
    "ke",
    "dari",
    "untuk",
    "dengan",
    "ini",
    "itu",
    "saya",
    "kamu",
    "anda",
    "tidak",
    "bisa",
    "apakah",
    "siapa",
    "kapan",
    "dimana",
    "mengapa",
    "kenapa",
    "berapa",
    "adalah",
    "pada",
    "atau",
    "jika",
    "agar",
    "perangkat",
    "suhu",
    "mengatur",
    "ulang",
    "tolong",
    "halo",
    "kembali",
    "pengaturan",
    "pabrik",
    "langkah",
    "selanjutnya",
    "bagaimanakah",
    "harga",
    "buatkan",
];

/// Heuristic: Indonesian if at least two (or a third of all) words are common Indonesian words.
pub fn detect(text: &str) -> Lang {
    let words: Vec<String> = text
        .split(|c: char| !c.is_alphabetic())
        .filter(|w| !w.is_empty())
        .map(|w| w.to_lowercase())
        .collect();
    if words.is_empty() {
        return Lang::En;
    }
    let hits = words
        .iter()
        .filter(|w| ID_WORDS.contains(&w.as_str()))
        .count();
    if hits >= 2 || hits * 3 >= words.len() {
        Lang::Id
    } else {
        Lang::En
    }
}

pub const ABSTAIN_EN: &str = "That's outside my scope. Try asking something else.";
pub const ABSTAIN_ID: &str = "Itu di luar cakupan saya. Coba tanyakan hal lain.";

pub fn abstain(lang: Lang) -> &'static str {
    match lang {
        Lang::En => ABSTAIN_EN,
        Lang::Id => ABSTAIN_ID,
    }
}

/// The question names a device that has no manual in the dataset.
pub const NO_DEVICE_EN: &str = "I don't have a manual for that device in this dataset.";
pub const NO_DEVICE_ID: &str = "Manual untuk perangkat itu tidak ada di dataset ini.";
/// The device is covered (or none is named), but the passages do not answer.
pub const NOT_COVERED_EN: &str = "The manuals don't cover that.";
pub const NOT_COVERED_ID: &str = "Hal itu tidak dibahas di manual.";

pub fn no_device(lang: Lang) -> &'static str {
    if lang == Lang::Id {
        NO_DEVICE_ID
    } else {
        NO_DEVICE_EN
    }
}

pub fn not_covered(lang: Lang) -> &'static str {
    if lang == Lang::Id {
        NOT_COVERED_ID
    } else {
        NOT_COVERED_EN
    }
}

pub fn empty_input(lang: Lang) -> &'static str {
    match lang {
        Lang::En => "Please enter a question or message.",
        Lang::Id => "Silakan masukkan pertanyaan atau pesan.",
    }
}

pub fn too_long(lang: Lang, max: usize) -> String {
    match lang {
        Lang::En => format!("That message is too long. Please keep it under {max} characters."),
        Lang::Id => format!("Pesan terlalu panjang. Mohon batasi di bawah {max} karakter."),
    }
}

pub fn unavailable(lang: Lang) -> &'static str {
    match lang {
        Lang::En => "The assistant is temporarily unavailable. Please try again in a moment.",
        Lang::Id => "Asisten sedang tidak tersedia. Silakan coba lagi sebentar lagi.",
    }
}

pub fn rate_limited(lang: Lang) -> &'static str {
    match lang {
        Lang::En => {
            "The assistant is receiving too many requests right now. Please wait a few seconds and try again."
        }
        Lang::Id => {
            "Asisten sedang menerima terlalu banyak permintaan. Tunggu beberapa detik lalu coba lagi."
        }
    }
}

pub fn timed_out(lang: Lang) -> &'static str {
    match lang {
        Lang::En => "The assistant took too long to respond. Please try again in a moment.",
        Lang::Id => "Asisten terlalu lama merespons. Silakan coba lagi sebentar lagi.",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_indonesian_and_english() {
        assert_eq!(
            detect("Bagaimana cara mengatur ulang perangkat ini?"),
            Lang::Id
        );
        assert_eq!(
            detect("Berapa suhu operasi yang direkomendasikan?"),
            Lang::Id
        );
        assert_eq!(
            detect("What is the recommended operating temperature?"),
            Lang::En
        );
        assert_eq!(
            detect("How do I reset the device to factory settings?"),
            Lang::En
        );
        assert_eq!(detect(""), Lang::En);
    }

    #[test]
    fn abstain_messages_are_fixed() {
        assert_eq!(
            abstain(Lang::En),
            "That's outside my scope. Try asking something else."
        );
        assert!(abstain(Lang::Id).starts_with("Itu di luar"));
    }
}
