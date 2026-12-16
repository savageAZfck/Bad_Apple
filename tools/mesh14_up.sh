#!/bin/bash
# Bring up the 14B escalation brain on loopback.
#
# Default split mode:
#   GPU rank 0  :8741  layers 0-20  (MLX, embed, drives the mesh)
#   ANE rank 1  :8744  layers 20-40 (native mil_infer/e5rt, head — no CoreML)
#
# Full-GPU mode (BADAPPLE_MESH14_MODE=full or --full):
#   GPU rank 0  :8741  full 4-bit Qwen3-14B on Metal (world 1, serial K=1)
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
FULL_SRC="${BADAPPLE_14B_FULL_MODEL:-$HOME/models/qwen3-14b-4bit-mlx}"
FULL_DIR="${BADAPPLE_14B_FULL_SHARD_DIR:-$HOME/.cache/huggingface/hub/q14-full/model}"
LOG0=/tmp/mesh14_gpu.log
LOG1=/tmp/mesh14_ane.log

stop_listener() {
    local port="$1" pids
    pids="$(lsof -nP -t -iTCP:"$port" -sTCP:LISTEN 2>/dev/null | tr '\n' ' ' || true)"
    if [ -n "$pids" ]; then
        # shellcheck disable=SC2086
        kill $pids 2>/dev/null || true
        sleep 0.4
        pids="$(lsof -nP -t -iTCP:"$port" -sTCP:LISTEN 2>/dev/null | tr '\n' ' ' || true)"
        if [ -n "$pids" ]; then
            # shellcheck disable=SC2086
            kill -9 $pids 2>/dev/null || true
        fi
    fi
}

down_mesh() {
    pkill -f 'badapple-ane-rank --listen 127.0.0.1:8744' || true
    # Older --down only matched an env string that is not in argv; kill by
    # listening ports instead so the GPU rank really stops. Never pkill all
    # badapple-engine processes — the Brain 2 8B daemon is one too.
    stop_listener 8741
    stop_listener 8744
    echo "mesh14 ranks stopped"
}

if [ "${1:-}" = "--down" ]; then
    down_mesh
    exit 0
fi

MODE="${BADAPPLE_MESH14_MODE:-split}"
if [ "${1:-}" = "--full" ]; then
    MODE=full
fi

ane_bridge="${BADAPPLE_ANE_BRIDGE:-}"
if [ -z "$ane_bridge" ]; then
    if [ -s "$BIN/libBadAppleANEBridge.dylib" ]; then
        ane_bridge="$BIN/libBadAppleANEBridge.dylib"
    else
        ane_bridge="$HOME/mil_spec/target/release/libBadAppleANEBridge.dylib"
    fi
fi

ensure_full_shard() {
    if [ -f "$FULL_DIR/mesh_brain_rank.json" ] && \
       [ -f "$FULL_DIR/model-00001-of-00002.safetensors" ] && \
       [ -f "$FULL_DIR/model-00002-of-00002.safetensors" ]; then
        return 0
    fi
    [ -d "$FULL_SRC" ] || { echo "missing full 14B model dir: $FULL_SRC" >&2; exit 1; }
    mkdir -p "$FULL_DIR"
    for f in README.md added_tokens.json config.json merges.txt \
             model.safetensors.index.json special_tokens_map.json \
             tokenizer.json tokenizer_config.json vocab.json; do
        if [ -f "$FULL_SRC/$f" ]; then
            cp -f "$FULL_SRC/$f" "$FULL_DIR/$f"
        fi
    done
    for f in "$FULL_SRC"/model-*.safetensors; do
        [ -f "$f" ] || continue
        name="$(basename "$f")"
        ln -f "$f" "$FULL_DIR/$name" 2>/dev/null || cp "$f" "$FULL_DIR/$name"
    done
    cat > "$FULL_DIR/mesh_brain_rank.json" <<'JSON'
{
  "rank": 0,
  "world": 1,
  "host": "127.0.0.1:8741",
  "nextHost": null,
  "hasEmbed": true,
  "hasHead": true,
  "layerStart": 0,
  "layerEnd": 40
}
JSON
    cat > "$FULL_DIR/shard.json" <<'JSON'
{"rank":0,"world":1,"host":"127.0.0.1:8741","next_host":null,"layer_start":0,"layer_end":40,"has_embed":true,"has_head":true,"tie_embeddings":false}
JSON
}

for f in "$BIN/badapple-engine"; do
    [ -e "$f" ] || { echo "missing: $f" >&2; exit 1; }
done

if [ "$MODE" = "full" ]; then
    ensure_full_shard
    if ! lsof -nP -iTCP:8741 -sTCP:LISTEN >/dev/null 2>&1; then
        echo "booting full 14B GPU :8741 (4-bit MLX, serial K=1)..."
        nohup env BADAPPLE_SHARD_DIR="$FULL_DIR" \
            BADAPPLE_ANE_BRIDGE="$ane_bridge" \
            BADAPPLE_ANE_DRAFT="${BADAPPLE_ANE_DRAFT:-0}" \
            BADAPPLE_SPEC_DRAFTS="${BADAPPLE_SPEC_DRAFTS:-0}" \
            BADAPPLE_SPEC_DEBUG="${BADAPPLE_SPEC_DEBUG:-1}" \
            BADAPPLE_MESH_TIMEOUT="${BADAPPLE_MESH_TIMEOUT:-600}" \
            "$BIN/badapple-engine" >"$LOG0" 2>&1 &
    fi
    for _ in $(seq 1 90); do
        lsof -nP -iTCP:8741 -sTCP:LISTEN >/dev/null 2>&1 && {
            echo "mesh14 up (full GPU 14B): :8741 (layers 0-40)"
            exit 0
        }
        sleep 1
    done
    echo "full 14B GPU failed to listen — check $LOG0" >&2
    tail -n 20 "$LOG0" >&2 || true
    exit 1
fi

for f in "$PREFIX_DIR/shard.json" "$TAIL_MANIFEST" "$TOKENIZER" \
         "$BIN/badapple-ane-rank" "$BIN/badapple-engine"; do
    [ -e "$f" ] || { echo "missing: $f" >&2; exit 1; }
done

# On a 16 GB host the 4B ANE drafter plus the 14B split cortex overcommits
# memory and causes SSD swap thrash. Default the drafter off there unless the
# caller explicitly overrides BADAPPLE_ANE_DRAFT.
HOST_MEM="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
DRAFT_DEFAULT=1
if [ "$HOST_MEM" -gt 0 ] && [ "$HOST_MEM" -le 17179869184 ]; then
    DRAFT_DEFAULT=0
fi
ANE_DRAFT="${BADAPPLE_ANE_DRAFT:-$DRAFT_DEFAULT}"
if [ -n "${BADAPPLE_SPEC_DRAFTS:-}" ]; then
    SPEC_DRAFTS="$BADAPPLE_SPEC_DRAFTS"
elif [ "$ANE_DRAFT" = "0" ]; then
    SPEC_DRAFTS=0
else
    SPEC_DRAFTS=4
fi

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
    for i in $(seq 1 120); do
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
if ! lsof -nP -iTCP:8741 -sTCP:LISTEN >/dev/null 2>&1; then
    echo "booting GPU prefix :8741 (layers 0-20)..."
    nohup env BADAPPLE_SHARD_DIR="$PREFIX_DIR" \
        BADAPPLE_ANE_BRIDGE="$ane_bridge" \
        BADAPPLE_ANE_DRAFT="$ANE_DRAFT" \
        BADAPPLE_ANE_DRAFT_KEEP_RESIDENT="${BADAPPLE_ANE_DRAFT_KEEP_RESIDENT:-1}" \
        BADAPPLE_DRAFT_MODEL="${BADAPPLE_DRAFT_MODEL:-$HOME/.bad_apple/ane/conversion_manifest.json}" \
        BADAPPLE_ANE_BACKEND="${BADAPPLE_ANE_BACKEND:-milinfer}" \
        BADAPPLE_SPEC_DRAFTS="$SPEC_DRAFTS" \
        BADAPPLE_SPEC_DEBUG="${BADAPPLE_SPEC_DEBUG:-1}" \
        BADAPPLE_MESH_TIMEOUT="${BADAPPLE_MESH_TIMEOUT:-600}" \
        "$BIN/badapple-engine" >"$LOG0" 2>&1 &
fi

echo "waiting for ranks..."
for i in $(seq 1 120); do
    a=$(lsof -nP -iTCP:8741 -sTCP:LISTEN >/dev/null 2>&1 && echo up || echo -)
    b=$(lsof -nP -iTCP:8744 -sTCP:LISTEN >/dev/null 2>&1 && echo up || echo -)
    [ "$a" = up ] && [ "$b" = up ] && { echo "mesh14 up: :8741 (GPU 0-20) -> :8744 (ANE 20-40)"; exit 0; }
    sleep 2
done
echo "timed out — check $LOG0 and $LOG1" >&2
exit 1
