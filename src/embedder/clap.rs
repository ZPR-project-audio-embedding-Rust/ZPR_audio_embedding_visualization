use std::sync::Mutex;

use anyhow::Result;
use hf_hub::HFClient;
use ort::{environment::Environment, session::Session, value::Tensor};

use crate::embedder::{
    ClapVariant, Embedding, EmbeddingModel,
    audio::{compute_log_mel, decode_to_mono, prepare_waveform},
    l2_normalize,
    text::TextPreprocessor,
};

static ORT_ENV: Mutex<Option<Environment>> = Mutex::new(None);

#[derive(Debug)]
pub struct ClapEmbedder {
    clap_variant: ClapVariant,
    text_session: Mutex<Session>,
    audio_session: Mutex<Session>,
    text_preprocessor: TextPreprocessor,
}

/// Returns the process-wide ONNX Runtime environment, creating it on first use.
///
/// `ort` allows only one environment per process: a second `ort::init().build()` fails, even
/// after the first environment is dropped. Get the environment from here instead of building one.
pub fn get_or_init_environment() -> Result<Environment> {
    let mut guard = ORT_ENV
        .lock()
        .map_err(|e| anyhow::anyhow!("ORT environment lock poisoned: {e}"))?;

    if let Some(env) = guard.as_ref() {
        return Ok(env.clone());
    }

    let env = ort::init().with_name("clap").build()?;
    *guard = Some(env.clone());
    Ok(env)
}

impl ClapEmbedder {
    pub async fn load(variant: ClapVariant) -> Result<Self> {
        let hf_client = HFClient::new()?;
        let (owner, repo_name) = variant.hf_repo();
        let repo = hf_client.model(owner, repo_name);

        let tokenizer_file = repo
            .download_file()
            .filename("tokenizer.json")
            .send()
            .await?;
        let text_file = repo
            .download_file()
            .filename("onnx/text_model.onnx")
            .send()
            .await?;
        let audio_file = repo
            .download_file()
            .filename("onnx/audio_model.onnx")
            .send()
            .await?;

        let environment = get_or_init_environment()?;

        let (text_session, audio_session, text_preprocessor) =
            tokio::task::spawn_blocking(move || -> Result<_> {
                let text_session = Session::builder(&environment)?.commit_from_file(text_file)?;
                let audio_session = Session::builder(&environment)?.commit_from_file(audio_file)?;
                let text_preprocessor = TextPreprocessor::from_file(tokenizer_file)?;
                Ok((text_session, audio_session, text_preprocessor))
            })
            .await??;

        Ok(Self {
            clap_variant: variant,
            text_session: Mutex::new(text_session),
            audio_session: Mutex::new(audio_session),
            text_preprocessor,
        })
    }
}

impl EmbeddingModel for ClapEmbedder {
    fn name(&self) -> &str {
        self.clap_variant.hf_repo().1
    }

    fn dim(&self) -> usize {
        512
    }

    fn embed_text(&self, text: &str) -> Result<Embedding> {
        let tokenized = self.text_preprocessor.encode(text)?;

        let input_ids = Tensor::from_array(tokenized.input_ids)?;
        let mut session = self
            .text_session
            .lock()
            .map_err(|e| anyhow::anyhow!("Text session lock poisoned: {e}"))?;

        let outputs = session.run(ort::inputs![
            "input_ids" => input_ids,
        ])?;

        let embedded_text: Embedding = outputs[0]
            .try_extract_array::<f32>()?
            .iter()
            .copied()
            .collect();

        Ok(l2_normalize(embedded_text))
    }

    fn embed_audio(&self, audio_bytes: &[u8]) -> Result<Embedding> {
        let (decoded_audio, sample_rate) = decode_to_mono(audio_bytes)?;
        let audio_waveform = prepare_waveform(decoded_audio, sample_rate)?;
        let log_mel_spectrum = compute_log_mel(&audio_waveform)?;

        let inputs = ort::inputs!["input_features" => Tensor::from_array(log_mel_spectrum)?];

        let mut session = self
            .audio_session
            .lock()
            .map_err(|e| anyhow::anyhow!("Error: {e}"))?;
        let outputs = session.run(inputs)?;

        let embedded_audio = outputs[0]
            .try_extract_array::<f32>()?
            .iter()
            .copied()
            .collect();

        Ok(l2_normalize(embedded_audio))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ort_environment_is_created_once_and_reused() {
        assert!(get_or_init_environment().is_ok());
        assert!(get_or_init_environment().is_ok());
    }

    #[tokio::test]
    #[ignore = "Required downloading model weights from repo"]
    async fn load_clap_and_embed_text() {
        let embedder = ClapEmbedder::load(ClapVariant::General).await.unwrap();

        let emb_rock_1 = embedder.embed_text("energetic rock guitar").unwrap();
        let emb_rock_2 = embedder.embed_text("heavy electric guitar solo").unwrap();
        let emb_piano = embedder.embed_text("quiet classical piano").unwrap();

        assert_eq!(emb_rock_1.len(), 512);

        let norm = emb_rock_1.dot(&emb_rock_1).sqrt();
        assert!((norm - 1.0).abs() < 1e-5);

        let sim_related = emb_rock_1.dot(&emb_rock_2);
        let sim_unrelated = emb_rock_1.dot(&emb_piano);
        assert!(sim_related > sim_unrelated);
    }
}
