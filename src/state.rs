use std::sync::{Arc, RwLock};

use crate::api::dto::ProjectionMethod;
use ndarray::Array1;
use uuid::Uuid;

pub trait EmbeddingModel: Send + Sync {
    fn embed(&self, audio_bytes: &[u8]) -> Result<Array1<f32>, String>;
}
#[derive(Debug)]
pub struct MockEmbeddingModel;

impl EmbeddingModel for MockEmbeddingModel {
    fn embed(&self, _audio_bytes: &[u8]) -> Result<Array1<f32>, String> {
        Ok(Array1::zeros(128))
    }
}

struct TrackEntry {
    id: Uuid,
    name: String,
    embedding: Array1<f32>,
    x: i32,
    y: i32,
    audio_bytes: Option<Vec<u8>>,
    content_type: Option<String>,
}

struct WorkspaceData {
    pub tracks: Vec<TrackEntry>,
    pub method: ProjectionMethod,
}

#[derive(Clone)]
struct AppState {
    pub embedder: Arc<dyn EmbeddingModel>,
    pub workspace: Arc<RwLock<WorkspaceData>>,
}
