use anyhow::Result;
use ndarray::Array2;
use std::path::Path;
use tokenizers::{PaddingParams, PaddingStrategy, Tokenizer, TruncationParams};

const MAX_LENGTH: usize = 77;

#[derive(Debug)]
pub struct TokenizedText {
    pub input_ids: Array2<i64>,
    pub attention_mask: Array2<i64>,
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
        let text_tokenizer_padding = PaddingParams {
            strategy: PaddingStrategy::Fixed(MAX_LENGTH),
            ..Default::default()
        };

        tokenizer
            .with_truncation(Some(text_tokenizer_truncation))
            .map_err(|e| anyhow::anyhow!("Error: {e}"))?;
        tokenizer.with_padding(Some(text_tokenizer_padding));

        Ok(Self { tokenizer })
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let text_tokenizer: Tokenizer =
            Tokenizer::from_file(path).map_err(|e| anyhow::anyhow!("Error: {e}"))?;
        Self::from_tokenizer(text_tokenizer)
    }

    pub fn encode(&self, text_in: &str) -> Result<TokenizedText> {
        let array_shape = (1, MAX_LENGTH);
        let tokenized_text = self
            .tokenizer
            .encode(text_in, true)
            .map_err(|e| anyhow::anyhow!("Error: {e}"))?;

        let ids = tokenized_text.get_ids().iter().map(|&x| x as i64).collect();
        let ids_array = Array2::from_shape_vec(array_shape, ids)?;

        let attention = tokenized_text
            .get_attention_mask()
            .iter()
            .map(|&x| x as i64)
            .collect();
        let attention_array = Array2::from_shape_vec(array_shape, attention)?;

        let tokenized_text = TokenizedText {
            input_ids: ids_array,
            attention_mask: attention_array,
        };

        Ok(tokenized_text)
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
    fn encodes_and_pads_short_text() {
        let preprocessor = make_test_preprocessor();
        let encoded = preprocessor.encode("rock jazz").unwrap();

        assert_eq!(encoded.input_ids.shape(), &[1, MAX_LENGTH]);
        assert_eq!(encoded.attention_mask.shape(), &[1, MAX_LENGTH]);

        assert_eq!(encoded.input_ids[[0, 0]], 2);
        assert_eq!(encoded.input_ids[[0, 1]], 3);
        assert_eq!(encoded.attention_mask[[0, 0]], 1);
        assert_eq!(encoded.attention_mask[[0, 1]], 1);

        assert_eq!(encoded.attention_mask[[0, 2]], 0);
        assert_eq!(encoded.attention_mask[[0, MAX_LENGTH - 1]], 0);
    }

    #[test]
    fn truncates_text_longer_than_max_length() {
        let preprocessor = make_test_preprocessor();
        let long_text = "rock ".repeat(100);
        let encoded = preprocessor.encode(&long_text).unwrap();

        assert_eq!(encoded.input_ids.shape(), &[1, MAX_LENGTH]);
        assert_eq!(encoded.attention_mask[[0, MAX_LENGTH - 1]], 1);
    }
}
