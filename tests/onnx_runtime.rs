use ort::session::Session;
use zpr_audio_embedding_visualization::embedder::clap::get_or_init_environment;

#[test]
fn onnx_runtime_starts() {
    let environment = get_or_init_environment().unwrap();
    assert!(Session::builder(&environment).is_ok());
}

#[test]
fn several_sessions_share_one_environment() {
    let first = get_or_init_environment().unwrap();
    let second = get_or_init_environment().unwrap();
    assert!(Session::builder(&first).is_ok());
    assert!(Session::builder(&second).is_ok());
}
