use std::{
    f32::consts::PI,
    fmt,
    sync::{Arc, RwLock},
};

use axum::body::Bytes;
use uuid::Uuid;

use crate::{
    api::dto::{EmbeddingPoint, ProjectionMethod, WorkspaceResponse},
    embedder::{Embedding, EmbeddingModel},
};

#[derive(Debug, Clone)]
pub struct TrackEntry {
    pub id: Uuid,
    pub name: String,
    pub embedding: Embedding,
    pub x: f32,
    pub y: f32,
    pub audio_bytes: Option<Bytes>,
    pub content_type: Option<String>,
}

#[derive(Debug, Default)]
pub struct WorkspaceData {
    pub tracks: Vec<TrackEntry>,
    pub method: ProjectionMethod,
}

impl WorkspaceData {
    pub fn to_response(&self, scores: Option<&[f32]>) -> WorkspaceResponse {
        let points = self
            .tracks
            .iter()
            .enumerate()
            .map(|(idx, track)| EmbeddingPoint {
                id: track.id,
                name: track.name.clone(),
                x: track.x,
                y: track.y,
                has_audio: track.audio_bytes.is_some(),
                similarity_score: scores.and_then(|s| s.get(idx).copied()),
            })
            .collect();

        WorkspaceResponse {
            points,
            method: self.method,
        }
    }

    pub fn recompute_layout(&mut self) {
        let total = self.tracks.len();
        if total == 0 {
            return;
        }
        if total == 1 {
            if let Some(first) = self.tracks.first_mut() {
                first.x = 0.0;
                first.y = 0.0;
            }
            return;
        }

        for (i, track) in self.tracks.iter_mut().enumerate() {
            let angle = 2.0 * PI * (i as f32) / (total as f32);
            track.x = angle.cos();
            track.y = angle.sin();
        }
    }
}

#[derive(Clone)]
pub struct AppState {
    pub embedder: Arc<dyn EmbeddingModel>,
    pub workspace: Arc<RwLock<WorkspaceData>>,
}

impl AppState {
    pub fn new(embedder: Arc<dyn EmbeddingModel>) -> Self {
        Self {
            embedder,
            workspace: Arc::new(RwLock::new(WorkspaceData::default())),
        }
    }
}

impl fmt::Debug for AppState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AppState")
            .field("embedder_model", &self.embedder.name())
            .field("workspace", &self.workspace)
            .finish()
    }
}
