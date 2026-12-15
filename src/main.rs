use std::{net::SocketAddr, sync::Arc};

use tracing_subscriber::EnvFilter;
use zpr_audio_embedding_visualization::{
    api,
    embedder::{ClapVariant, clap::ClapEmbedder},
    state::AppState,
};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();

    tracing::info!("Loading LAION-CLAP model...");
    let embedder = Arc::new(ClapEmbedder::load(ClapVariant::General).await?);
    let state = AppState::new(embedder);

    let addr = SocketAddr::from(([127, 0, 0, 1], 3000));
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!("Listening on http://{addr}");
    axum::serve(listener, api::router(state)).await?;
    Ok(())
}
