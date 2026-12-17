#!/bin/bash
# provetribrain_p2_m2_switch.sh — M2 switch gate.
#
# 1. Prove Leviathan rejection sampling is lossless on a fixed distribution.
# 2. Measure e5rt ANE context-switch latency between 4B draft layer and
#    14B target layer using actual coreml shard MILs.
# 3. Lock time_slicing if t_switch <= 15 ms, else nvme_layer_batched.
# Fail-closed: exits non-zero if a measurement or proof fails.
set -u

ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN=${BIN:-$ROOT/target/release/coyote-apple}
DRAFT_DIR=${DRAFT_DIR:-$HOME/.bad_apple/ane/layer_s00-01.mlmodelc}
TARGET_DIR=${TARGET_DIR:-$ROOT/../ane_artifacts/qwen14b_tail_q8_coreml/layer_s20-21.mlmodelc}
DRAFT_MIL=${DRAFT_MIL:-$DRAFT_DIR/model.mil}
TARGET_MIL=${TARGET_MIL:-$TARGET_DIR/model.mil}
CACHE_ROOT=${CACHE_ROOT:-$HOME/.cache/coyote-apple/tribrain/m2}
RECEIPTS=${RECEIPTS:-$CACHE_ROOT/receipts.jsonl}
ITERS=${ITERS:-10}
SOLO_ITERS=${SOLO_ITERS:-3}
ROUNDS=${ROUNDS:-200000}
THRESHOLD_MS=${THRESHOLD_MS:-15}

fail() { echo "M2 FAIL: $*" >&2; exit 1; }
[ -x "$BIN" ] || fail "missing binary: $BIN (run cargo build --release)"
[ -f "$DRAFT_MIL" ] || fail "missing 4B draft MIL: $DRAFT_MIL"
[ -f "$TARGET_MIL" ] || fail "missing 14B target MIL: $TARGET_MIL"
mkdir -p "$CACHE_ROOT" || fail "cannot create $CACHE_ROOT"

echo "M2 switch gate"
echo "  draft 4B: $DRAFT_MIL"
echo "  target 14B: $TARGET_MIL"

echo "[1/3] Leviathan lossless self-test"
if ! "$BIN" tribrain leviathan --selftest --rounds "$ROUNDS" --receipt "$RECEIPTS" \
     > "$CACHE_ROOT/leviathan.json"; then
  cat "$CACHE_ROOT/leviathan.json" >&2 || true
  fail "Leviathan lossless proof failed"
fi
grep -q '"lossless": true' "$CACHE_ROOT/leviathan.json" || fail "leviathan did not report lossless=true"
echo "  lossless: true"

echo "[2/3] e5rt ANE context-switch timing (iters=$ITERS solo=$SOLO_ITERS)"
export ESP_KEEP_CACHE=1
if ! "$BIN" tribrain switch \
      --draft-mil "$DRAFT_MIL" --target-mil "$TARGET_MIL" \
      --cache-dir "$CACHE_ROOT/e5_cache" \
      --iters "$ITERS" --solo-iters "$SOLO_ITERS" --receipt "$RECEIPTS" \
      > "$CACHE_ROOT/switch.json"; then
  cat "$CACHE_ROOT/switch.json" >&2 || true
  fail "switch timing failed"
fi
cat "$CACHE_ROOT/switch.json"

t_switch=$(sed -n 's/.*"t_switch_ms": *\([^,}]*\).*/\1/p' "$CACHE_ROOT/switch.json" | head -1)
decision=$(sed -n 's/.*"decision": *"\([^"]*\)".*/\1/p' "$CACHE_ROOT/switch.json" | head -1)
[ -n "$t_switch" ] || fail "missing t_switch_ms"
[ -n "$decision" ] || fail "missing decision"

echo "[3/3] decision gate (threshold ${THRESHOLD_MS} ms)"
expected=$(awk -v t="$t_switch" -v th="$THRESHOLD_MS" 'BEGIN {print (t <= th) ? "time_slicing" : "nvme_layer_batched"}')
[ "$decision" = "$expected" ] || fail "decision $decision does not match threshold rule ($expected)"
case "$decision" in
  time_slicing|nvme_layer_batched) ;;
  *) fail "invalid decision: $decision" ;;
esac
if ! "$BIN" tribrain verify-receipts "$RECEIPTS" > "$CACHE_ROOT/receipts_verify.json"; then
  fail "receipt chain verification failed"
fi
cat "$CACHE_ROOT/receipts_verify.json"
echo "M2 PASS: t_switch=${t_switch} ms -> $decision"
