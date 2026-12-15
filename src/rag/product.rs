//! Product identity of a manual. Many manuals share wording ("Do not operate the fixture if the ambient
//! temperature exceeds 40 C"), so a chunk alone does not say which product it describes. Every chunk is
//! therefore stamped with a unique product id and the product name before it is embedded and indexed:
//! the vector, the keyword lane and the LLM context all see which product a passage belongs to.

use super::chunk::NewChunk;
use crate::agent::scope::{DEVICES, device_of};

/// A product's unique id and display name.
#[derive(Debug, Clone, PartialEq)]
pub struct Product {
    pub id: String,
    pub name: String,
}

fn slug(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_uppercase());
        } else if !out.is_empty() && !out.ends_with('-') {
            out.push('-');
        }
    }
    out.trim_end_matches('-').to_string()
}

/// Id of the product described by `file_name`: the slug of its name (`ALPHA-BEAM-700`). Two manuals for the
/// same product name stay distinct through the first characters of their file stem (`A-LEDA-WASH-K5-K10-K20-F5B5`).
/// A file that is not in the device map gets its own file stem as id, so nothing is ever left unlabelled.
pub fn product_of(file_name: &str) -> Product {
    let stem = file_name.strip_suffix(".pdf").unwrap_or(file_name);
    let Some(name) = device_of(file_name) else {
        return Product {
            id: slug(stem),
            name: stem.to_string(),
        };
    };
    let shared = DEVICES.iter().filter(|(_, d)| *d == name).count() > 1;
    let id = if shared {
        format!(
            "{}-{}",
            slug(name),
            slug(&stem.chars().take(4).collect::<String>())
        )
    } else {
        slug(name)
    };
    Product {
        id,
        name: name.to_string(),
    }
}

/// One-line header put in front of every chunk of the product.
pub fn header(p: &Product) -> String {
    format!("[Product: {} | ID: {}]", p.name, p.id)
}

/// Stamp each chunk with its product header (idempotent: an already stamped chunk is left alone).
pub fn stamp(file_name: &str, chunks: &mut [NewChunk]) {
    let head = header(&product_of(file_name));
    for c in chunks {
        if !c.content.starts_with(&head) {
            c.content = format!("{head}\n{}", c.content);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_unique_per_manual_even_for_shared_product_names() {
        let ids: std::collections::BTreeSet<String> =
            DEVICES.iter().map(|(f, _)| product_of(f).id).collect();
        assert_eq!(ids.len(), DEVICES.len());
        assert_eq!(product_of("f55d228d13c5f8.pdf").id, "ALPHA-BEAM-700");
        assert_eq!(
            product_of("f5d96220c65ba4.pdf").id,
            "A-LEDA-WASH-K5-K10-K20-F5D9"
        );
    }

    #[test]
    fn unknown_file_still_gets_an_id() {
        let p = product_of("my manual.pdf");
        assert_eq!(p.id, "MY-MANUAL");
    }

    #[test]
    fn stamp_prefixes_every_chunk_once() {
        let mut cs = vec![NewChunk {
            page: 2,
            position: 0,
            content: "Max ambient 40 C".into(),
        }];
        stamp("f55d228d13c5f8.pdf", &mut cs);
        stamp("f55d228d13c5f8.pdf", &mut cs);
        assert_eq!(
            cs[0].content,
            "[Product: ALPHA BEAM 700 | ID: ALPHA-BEAM-700]\nMax ambient 40 C"
        );
    }
}
