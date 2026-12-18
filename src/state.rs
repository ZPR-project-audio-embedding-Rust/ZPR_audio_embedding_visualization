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

#[derive(Clone)]
pub struct TrackEntry {
    pub id: Uuid,
    pub name: String,
    pub embedding: Embedding,
    pub x: f32,
    pub y: f32,
    pub audio_bytes: Option<Bytes>,
    pub content_type: Option<String>,
}

impl fmt::Debug for TrackEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TrackEntry")
            .field("id", &self.id)
            .field("name", &self.name)
            .field("x", &self.x)
            .field("y", &self.y)
            .field("embedding_dim", &self.embedding.len())
            .field("audio_size", &self.audio_bytes.as_ref().map(Bytes::len))
            .field("content_type", &self.content_type)
            .finish()
    }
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

    // Placeholder until UMAP / t-SNE is implemented: spreads the points evenly on a circle.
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
            // try_read so logging never waits on (or deadlocks with) a held write lock.
            .field(
                "tracks",
                &self.workspace.try_read().map(|w| w.tracks.len()).ok(),
            )
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedder::MockEmbedder;

    fn entry_with_audio(size: usize) -> TrackEntry {
        TrackEntry {
            id: Uuid::nil(),
            name: "a.wav".to_owned(),
            embedding: Embedding::zeros(512),
            x: 0.0,
            y: 0.0,
            audio_bytes: Some(Bytes::from(vec![0; size])),
            content_type: None,
        }
    }

    #[test]
    fn track_debug_shows_audio_size_not_bytes() {
        let debug = format!("{:?}", entry_with_audio(1_000_000));
        assert!(debug.contains("audio_size: Some(1000000)"), "{debug}");
        assert!(debug.len() < 300, "{debug}");
    }

    #[test]
    fn app_state_debug_shows_track_count() {
        let state = AppState::new(Arc::new(MockEmbedder::new(512)));
        state
            .workspace
            .write()
            .unwrap()
            .tracks
            .push(entry_with_audio(1_000_000));

        let debug = format!("{state:?}");
        assert!(debug.contains("tracks: Some(1)"), "{debug}");
        assert!(debug.len() < 300, "{debug}");
    }
}
