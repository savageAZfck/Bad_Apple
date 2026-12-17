#!/usr/bin/env bash
# Build coyote-apple with Bad Apple's mind extern plugin.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE="${COYOTE_APPLE_DIR:-$ROOT/../../coyote-apple}"

[ -f "$ENGINE/Cargo.toml" ] || { printf 'missing coyote-apple checkout: %s\n' "$ENGINE" >&2; exit 1; }

COYOTE_PLUGIN_SRC="$ROOT/plugin.rs" \
    CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}" \
    cargo build --release --manifest-path "$ENGINE/Cargo.toml"

echo "built: ${CARGO_TARGET_DIR:-$ROOT/target}/release/coyote-apple"
echo "CYO_PATH must include $ROOT/../coyote for import \"mind\""
