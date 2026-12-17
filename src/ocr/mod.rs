//! Sovereign pure-Rust OCR module for `PleIAs/Pleias-OCR` (`rec_base`).
//!
//! Implements the 2.79M-parameter `RecFast` (`ir1` stem + 10 `Conv1dBlock`s +
//! `LayerNorm` + CTC `head`) architecture in 100% pure Rust (zero Python, zero
//! `unsafe`), with:
//!
//! - Bidirectional `SafeTensors` ↔ `.apr` v2 (FP32 and INT8/Q8) conversion
//! - Exact forward-pass inference matching upstream `PleIAs/Pleias-OCR`
//! - Numerically stable log-space CTC loss and backward pass
//! - Pure-Rust synthetic code/terminal/TUI line rendering across monospace fonts
//! - Frozen-stem + top-block/head CTC fine-tuning with anchor regularization
//! - Falsifiable CER, WER, hard-punctuation, and anti-forgetting evaluation

pub mod ctc;
pub mod eval;
pub mod finetune;
pub mod model;
pub mod synth;

use crate::error::{CookbookError, Result};
use std::collections::HashMap;
use std::path::Path;

/// Printable ASCII characters used as the default offline vocabulary for CI/unit tests.
pub const DEFAULT_ASCII_CHARS: &str =
    " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~";

/// CTC character vocabulary matching `PleIAs/Pleias-OCR` `vocabs.json["base"]`.
///
/// Indexing convention (identical to upstream `pleias_ocr/rec.py`):
/// - `0`: CTC blank token
/// - `1`: unknown / empty token
/// - `2 + i`: `chars[i]`
#[derive(Debug, Clone)]
pub struct Vocab {
    chars: Vec<String>,
    char_to_id: HashMap<String, usize>,
}

impl Vocab {
    /// Construct a vocabulary from an ordered list of token strings.
    #[must_use]
    pub fn from_chars(chars: Vec<String>) -> Self {
        let mut char_to_id = HashMap::with_capacity(chars.len());
        for (idx, ch) in chars.iter().enumerate() {
            char_to_id.entry(ch.clone()).or_insert(idx + 2);
        }
        Self { chars, char_to_id }
    }

    /// Construct the compact 95-character printable ASCII vocabulary (97 classes with blank + unk).
    #[must_use]
    pub fn default_ascii() -> Self {
        let chars = DEFAULT_ASCII_CHARS.chars().map(|c| c.to_string()).collect();
        Self::from_chars(chars)
    }

    /// Load the `base` vocabulary from upstream `vocabs.json` or a standalone JSON array file.
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let raw = std::fs::read_to_string(p).map_err(|e| {
            CookbookError::invalid_format(format!("failed to read vocab `{}`: {e}", p.display()))
        })?;
        Self::from_json_str(&raw)
    }

    /// Auto-discover `vocab.json` or `vocabs.json` next to `model_path` when `--vocab` is omitted.
    #[must_use]
    pub fn discover_sibling(model_path: &Path) -> Option<std::path::PathBuf> {
        let dir = model_path.parent()?;
        for name in ["vocab.json", "vocabs.json"] {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
        None
    }

    /// Verify that `self.num_classes()` matches a loaded model's CTC head output dimension.
    pub fn validate_for_model(&self, model_ncls: usize) -> Result<()> {
        if self.num_classes() != model_ncls {
            return Err(CookbookError::DimensionMismatch {
                expected: format!(
                    "{model_ncls} classes (pass --vocab vocab.json matching the model)"
                ),
                actual: format!("{} classes", self.num_classes()),
            });
        }
        Ok(())
    }

    /// Parse either `{"base": [...]}` or `[...]` JSON vocabulary format.
    pub fn from_json_str(raw: &str) -> Result<Self> {
        let val: serde_json::Value = serde_json::from_str(raw)
            .map_err(|e| CookbookError::invalid_format(format!("invalid vocab JSON: {e}")))?;
        let arr = if let Some(base) = val.get("base").and_then(|v| v.as_array()) {
            base
        } else if let Some(direct) = val.as_array() {
            direct
        } else {
            return Err(CookbookError::invalid_format(
                "vocab JSON must be an array or an object with a `base` array".to_string(),
            ));
        };
        let mut chars = Vec::with_capacity(arr.len());
        for item in arr {
            let s = item.as_str().ok_or_else(|| {
                CookbookError::invalid_format("vocab entry must be a string".to_string())
            })?;
            chars.push(s.to_string());
        }
        Ok(Self::from_chars(chars))
    }

    /// Serialize the vocabulary as a JSON array (compatible with `from_json_file`).
    pub fn to_json_string(&self) -> Result<String> {
        serde_json::to_string(&self.chars)
            .map_err(|e| CookbookError::Serialization(format!("vocab serialize: {e}")))
    }

    /// Total number of CTC output classes (`2 + chars.len()`).
    #[must_use]
    pub fn num_classes(&self) -> usize {
        self.chars.len() + 2
    }

    /// Borrow the underlying character list.
    #[must_use]
    pub fn chars(&self) -> &[String] {
        &self.chars
    }

    /// Look up the token string for a class id (`>= 2`).
    #[must_use]
    pub fn token(&self, id: usize) -> Option<&str> {
        if id >= 2 {
            self.chars.get(id - 2).map(String::as_str)
        } else {
            None
        }
    }

    /// Encode a UTF-8 string into CTC class IDs (`>= 2`). Unknown chars are skipped.
    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut ids = Vec::with_capacity(text.len());
        let mut buf = [0u8; 4];
        for ch in text.chars() {
            let s = ch.encode_utf8(&mut buf);
            if let Some(&id) = self.char_to_id.get(s) {
                ids.push(id);
            }
        }
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_vocab_roundtrip() {
        let v = Vocab::default_ascii();
        assert_eq!(v.num_classes(), 97);
        let ids = v.encode("fn main() -> Result<()> {}");
        assert_eq!(ids.len(), 26);
        let decoded: String = ids.iter().filter_map(|&id| v.token(id)).collect();
        assert_eq!(decoded, "fn main() -> Result<()> {}");
    }

    #[test]
    fn vocab_json_parses_both_shapes() {
        let wrapped = r#"{"base": [" ", "a", "b"]}"#;
        let v1 = Vocab::from_json_str(wrapped).expect("wrapped");
        assert_eq!(v1.num_classes(), 5);
        assert_eq!(v1.token(2), Some(" "));
        assert_eq!(v1.token(3), Some("a"));

        let direct = r#"[" ", "a", "b"]"#;
        let v2 = Vocab::from_json_str(direct).expect("direct");
        assert_eq!(v2.num_classes(), 5);
        assert_eq!(v2.encode("ab"), vec![3, 4]);
    }
}
