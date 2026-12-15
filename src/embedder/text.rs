use std::path::Path;

use anyhow::Result;
use ndarray::Array2;
use tokenizers::{Tokenizer, TruncationParams};

const MAX_LENGTH: usize = 77;

#[derive(Debug)]
pub struct TokenizedText {
    pub input_ids: Array2<i64>,
}

#[derive(Debug)]
pub struct TextPreprocessor {
    tokenizer: Tokenizer,
}

impl TextPreprocessor {
    pub fn from_tokenizer(mut tokenizer: Tokenizer) -> Result<Self> {
        let text_tokenizer_truncation = TruncationParams {
            max_length: MAX_LENGTH,
            ..Default::default()
        };

        tokenizer
            .with_truncation(Some(text_tokenizer_truncation))
            .map_err(|e| anyhow::anyhow!("Error: {e}"))?;
        tokenizer.with_padding(None);

        Ok(Self { tokenizer })
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let text_tokenizer: Tokenizer =
            Tokenizer::from_file(path).map_err(|e| anyhow::anyhow!("Error: {e}"))?;
        Self::from_tokenizer(text_tokenizer)
    }

    pub fn encode(&self, text_in: &str) -> Result<TokenizedText> {
        let tokenized_text = self
            .tokenizer
            .encode(text_in, true)
            .map_err(|e| anyhow::anyhow!("Error: {e}"))?;

        let ids: Vec<i64> = tokenized_text
            .get_ids()
            .iter()
            .map(|&x| i64::from(x))
            .collect();
        let seq_len = ids.len();
        let ids_array = Array2::from_shape_vec((1, seq_len), ids)?;

        Ok(TokenizedText {
            input_ids: ids_array,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_TOKENIZER_JSON: &str = r#"{
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": { "type": "Whitespace" },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": { "<unk>": 0, "<pad>": 1, "rock": 2, "jazz": 3 },
            "unk_token": "<unk>"
        }
    }"#;

    fn make_test_preprocessor() -> TextPreprocessor {
        let tokenizer = Tokenizer::from_bytes(TEST_TOKENIZER_JSON.as_bytes()).unwrap();
        TextPreprocessor::from_tokenizer(tokenizer).unwrap()
    }

    #[test]
    fn encodes_short_text_without_padding() {
        let preprocessor = make_test_preprocessor();
        let encoded = preprocessor.encode("rock jazz").unwrap();

        assert_eq!(encoded.input_ids.shape(), &[1, 2]);
        assert_eq!(encoded.input_ids[[0, 0]], 2);
        assert_eq!(encoded.input_ids[[0, 1]], 3);
    }

    #[test]
    fn truncates_text_longer_than_max_length() {
        let preprocessor = make_test_preprocessor();
        let long_text = "rock ".repeat(100);
        let encoded = preprocessor.encode(&long_text).unwrap();

        assert_eq!(encoded.input_ids.shape(), &[1, MAX_LENGTH]);
    }
}
