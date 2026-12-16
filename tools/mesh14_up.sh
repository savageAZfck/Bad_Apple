#!/bin/bash
# Bring up the 14B GPU+ANE split-brain mesh on loopback.
#
#   GPU rank 0  :8741  layers 0-20  (MLX, embed, drives the mesh)
#   ANE rank 1  :8744  layers 20-40 (native mil_infer/e5rt, head — no CoreML)
#
# Ask it:  badapple mesh-brain ask --to 127.0.0.1:8741 --prompt "..." --max-tokens N
# Kill it: tools/mesh14_up.sh --down
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/target/release"
ART="$ROOT/ane_artifacts"
# Rank-0 prefix lives under the HF cache so `badapple model add` accepts it
# (the daemon jails custom model paths to the cache root).
PREFIX_DIR="$HOME/.cache/huggingface/hub/q14-mesh/model"  # mesh_brain::build_shard output, layers 0-20
TAIL_MANIFEST="$ART/qwen14b_tail_q8_coreml/tail20_manifest.json"  # layers 20-40 relabeled 0-20 (legacy int8 ios19 emit)
TOKENIZER="$ART/qwen14b_tail_q8_coreml/tokenizer.json"
LOG0=/tmp/mesh14_gpu.log
LOG1=/tmp/mesh14_ane.log

if [ "${1:-}" = "--down" ]; then
    pkill -f 'badapple-ane-rank --listen 127.0.0.1:8744' || true
    pkill -f 'BADAPPLE_SHARD_DIR=.*q14-mesh' || true
    echo "mesh14 ranks stopped"
    exit 0
fi

for f in "$PREFIX_DIR/shard.json" "$TAIL_MANIFEST" "$TOKENIZER" "$BIN/badapple-ane-rank" "$BIN/badapple-engine"; do
    [ -e "$f" ] || { echo "missing: $f" >&2; exit 1; }
done

# ANE tail first — it is the slow boot (fold + compile through e5rt; ~56s for 20 shards).
# fp16 shards trip a cumulative plan-build -14 wall past ~17; 8-bit shards (330MB) work.
# BADAPPLE_ANE_BACKEND=milinfer forces the native e5rt path, bypassing CoreML plan-build.
start_tail() {
    nohup env BADAPPLE_ANE_BACKEND=milinfer BADAPPLE_ANE_MAX_PREWARM_MS=600000 \
        "$BIN/badapple-ane-rank" --listen 127.0.0.1:8744 \
        --manifest "$TAIL_MANIFEST" --tokenizer "$TOKENIZER" \
        --rank 1 --world 2 --layers 20-40 >"$LOG1" 2>&1 &
}

if ! pgrep -f 'badapple-ane-rank --listen 127.0.0.1:8744' >/dev/null; then
    echo "booting ANE tail :8744 (20 q8 shards, native e5rt, ~60s)..."
    start_tail
fi

# Wait for the ANE tail to finish compiling before starting the GPU prefix.
# Two ANE clients compiling at once can fail with op_create rc 13.
for attempt in 1 2; do
    for i in $(seq 1 60); do
        lsof -nP -iTCP:8744 -sTCP:LISTEN >/dev/null 2>&1 && break
        pgrep -f 'badapple-ane-rank --listen 127.0.0.1:8744' >/dev/null || break
        sleep 2
    done
    lsof -nP -iTCP:8744 -sTCP:LISTEN >/dev/null 2>&1 && break
    if [ "$attempt" -eq 1 ]; then
        echo "ANE tail did not come up; retrying once..."
        pkill -f 'badapple-ane-rank --listen 127.0.0.1:8744' || true
        sleep 2
        start_tail
    fi
done
if ! lsof -nP -iTCP:8744 -sTCP:LISTEN >/dev/null 2>&1; then
    echo "ANE tail failed to listen — check $LOG1" >&2
    tail -n 20 "$LOG1" >&2 || true
    exit 1
fi

# GPU prefix rank — fast boot (~10s for 20 layers).
if ! pgrep -f 'BADAPPLE_SHARD_DIR=.*q14-mesh' >/dev/null && \
   ! lsof -nP -iTCP:8741 -sTCP:LISTEN >/dev/null 2>&1; then
    echo "booting GPU prefix :8741 (layers 0-20)..."
    # Prefer the bridge shipped beside the release binaries; fall back to the
    # local mil_spec build for development checkouts.
    ane_bridge="${BADAPPLE_ANE_BRIDGE:-}"
    if [ -z "$ane_bridge" ]; then
        if [ -s "$BIN/libBadAppleANEBridge.dylib" ]; then
            ane_bridge="$BIN/libBadAppleANEBridge.dylib"
        else
            ane_bridge="$HOME/mil_spec/target/release/libBadAppleANEBridge.dylib"
        fi
    fi
    nohup env BADAPPLE_SHARD_DIR="$PREFIX_DIR" \
        BADAPPLE_ANE_BRIDGE="$ane_bridge" \
        BADAPPLE_ANE_DRAFT="${BADAPPLE_ANE_DRAFT:-1}" \
        BADAPPLE_ANE_DRAFT_KEEP_RESIDENT="${BADAPPLE_ANE_DRAFT_KEEP_RESIDENT:-1}" \
        BADAPPLE_DRAFT_MODEL="${BADAPPLE_DRAFT_MODEL:-$HOME/.bad_apple/ane/conversion_manifest.json}" \
        BADAPPLE_ANE_BACKEND="${BADAPPLE_ANE_BACKEND:-milinfer}" \
        BADAPPLE_SPEC_DRAFTS="${BADAPPLE_SPEC_DRAFTS:-4}" \
        BADAPPLE_SPEC_DEBUG="${BADAPPLE_SPEC_DEBUG:-1}" \
        "$BIN/badapple-engine" >"$LOG0" 2>&1 &
fi

echo "waiting for ranks..."
for i in $(seq 1 60); do
    a=$(lsof -nP -iTCP:8741 -sTCP:LISTEN >/dev/null 2>&1 && echo up || echo -)
    b=$(lsof -nP -iTCP:8744 -sTCP:LISTEN >/dev/null 2>&1 && echo up || echo -)
    [ "$a" = up ] && [ "$b" = up ] && { echo "mesh14 up: :8741 (GPU 0-20) -> :8744 (ANE 20-40)"; exit 0; }
    sleep 5
done
echo "timed out — check $LOG0 and $LOG1" >&2
exit 1
