#!/bin/bash
# provetribrain_p3_m3_gate.sh — M3 reversible KV + fail-closed memory gate.
#
# 1. Prove exact K/V recompute from every-m-layer residual checkpoints
#    (m=4 default) on the 40-layer geometry, with no KV quantization.
# 2. Prove the `.cy` `rev fn` inversion pair (examples/revlayer.cy).
# 3. Stream the 14B tail layer weights from NVMe under a double buffer and
#    enforce RSS_total + delta_swap <= LIMIT_MB (default 4096 MB) on every
#    token step, writing a SHA-256 hash-chained witness receipt per step.
# 4. Verify the receipt chain.
# Fail-closed: exits non-zero on any failed gate.
set -u

ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN=${BIN:-$ROOT/target/release/coyote-apple}
ENGINE=${COYOTE_APPLE_DIR:-$ROOT/../../coyote-apple}
TAIL_DIR=${TAIL_DIR:-$ROOT/../ane_artifacts/qwen14b_tail_q8_coreml}
CACHE_ROOT=${CACHE_ROOT:-$HOME/.cache/coyote-apple/tribrain/m3}
RECEIPTS=${RECEIPTS:-$CACHE_ROOT/receipts.jsonl}
LIMIT_MB=${LIMIT_MB:-4096}
STEPS=${STEPS:-20}
M=${M:-4}
LAYERS=${LAYERS:-40}

fail() { echo "M3 FAIL: $*" >&2; exit 1; }
[ -x "$BIN" ] || fail "missing binary: $BIN (run cargo build --release)"
[ -d "$TAIL_DIR" ] || fail "missing tail directory: $TAIL_DIR"
mkdir -p "$CACHE_ROOT" || fail "cannot create $CACHE_ROOT"
: > "$RECEIPTS"

echo "M3 gate: layers=$LAYERS m=$M limit=${LIMIT_MB} MB steps=$STEPS"

echo "[1/4] reversible residual recompute"
if ! "$BIN" tribrain revkv --layers "$LAYERS" --m "$M" > "$CACHE_ROOT/revkv.json"; then
  cat "$CACHE_ROOT/revkv.json" >&2 || true
  fail "revkv exact recompute failed"
fi
cat "$CACHE_ROOT/revkv.json"
grep -q '"exact_kv_recompute": true' "$CACHE_ROOT/revkv.json" || fail "K/V recompute is not exact"
grep -q '"no_kv_quantization": true' "$CACHE_ROOT/revkv.json" || fail "lossy KV quantization detected"

echo "[2/4] .cy rev fn proof"
if ! "$BIN" revcheck "$ENGINE/examples/revlayer.cy" > "$CACHE_ROOT/revcheck.txt"; then
  cat "$CACHE_ROOT/revcheck.txt" >&2 || true
  fail "revcheck failed on examples/revlayer.cy"
fi
tail -n 3 "$CACHE_ROOT/revcheck.txt"

echo "[3/4] NVMe layer streaming under RSS + swap gate"
if ! "$BIN" tribrain stream \
      --layers-dir "$TAIL_DIR" --steps "$STEPS" --limit-mb "$LIMIT_MB" \
      --m "$M" --receipts "$RECEIPTS" > "$CACHE_ROOT/stream.json"; then
  cat "$CACHE_ROOT/stream.json" >&2 || true
  fail "memory gate failed during streaming"
fi
cat "$CACHE_ROOT/stream.json"

echo "[4/4] receipt chain verification"
if ! "$BIN" tribrain verify-receipts "$RECEIPTS" > "$CACHE_ROOT/receipts_verify.json"; then
  fail "receipt chain verification failed"
fi
cat "$CACHE_ROOT/receipts_verify.json"
echo "M3 PASS: ${STEPS} token steps verified, limit ${LIMIT_MB} MB, receipts at $RECEIPTS"
