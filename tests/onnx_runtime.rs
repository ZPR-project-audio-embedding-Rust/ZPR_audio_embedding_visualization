use ort::session::Session;

#[test]
fn onnx_runtime_starts() {
    let environment = ort::init().build().unwrap();
    assert!(Session::builder(&environment).is_ok());
}
