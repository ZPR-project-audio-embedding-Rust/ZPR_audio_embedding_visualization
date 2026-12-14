#!/usr/bin/env sh
set -eu

cd "$(dirname "$0")/.."

lint() {
    cargo fmt --all --check
    cargo clippy --locked --all-targets --all-features -- -D warnings
    RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --document-private-items
}

unit() {
    if [ -f src/lib.rs ]; then
        cargo test --locked --lib --bins
        cargo test --locked --doc
    else
        cargo test --locked --bins
    fi
}

integration() {
    if [ -d tests ]; then
        cargo test --locked --test '*'
    else
        echo "No tests/ directory - skipping integration tests"
    fi
}

build() {
    cargo build --locked --release
}

case "${1:-all}" in
    lint) lint ;;
    unit) unit ;;
    integration) integration ;;
    build) build ;;
    all)
        lint
        unit
        integration
        ;;
    *)
        echo "usage: $0 [lint|unit|integration|build|all]" >&2
        exit 2
        ;;
esac
