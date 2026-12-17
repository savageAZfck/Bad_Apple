#!/bin/bash
# provetribrain_p1_m1_spike.sh — M1 Layer 20 latency spike, Route B (native e5rt).
#
# Route A (host-side pre-folded fp16) is dropped: it fails with
# e5_compiler_compile -> 11, has a truncated dense buffer, and uses >1 GB RSS.
#
# Route B executes Layer 20 through the working native e5rt path in
# coyote-apple (`tribrain m1`), compiling compact q8 weights directly into
# a durable e5 bundle cache. No host fp16 unpacking.
#
# Gates (fail-closed):
#   - warm wall time <= FLOOR_S (default 10.1 s)
#   - maximum resident set size <= RSS_LIMIT_MB (default 150 MB)
#   - numeric parity corr >= 0.999 vs a fresh independent compile
set -u

ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN=${BIN:-$ROOT/target/release/coyote-apple}
LAYER_DIR=${LAYER_DIR:-$ROOT/../ane_artifacts/qwen14b_tail_q8_coreml/layer_s20-21.mlmodelc}
MIL=${MIL:-$LAYER_DIR/model.mil}
CACHE_ROOT=${CACHE_ROOT:-$HOME/.cache/coyote-apple/tribrain/m1}
FLOOR_S=${FLOOR_S:-10.1}
RSS_LIMIT_MB=${RSS_LIMIT_MB:-150}
MIN_CORR=${MIN_CORR:-0.999}
STEPS=${STEPS:-1}
E5_CACHE="$CACHE_ROOT/e5_cache_l20"
REF_CACHE="$CACHE_ROOT/e5_ref_l20"
RECEIPT="$CACHE_ROOT/tribrain_m1_receipt.json"

fail() { echo "M1 FAIL: $*" >&2; exit 1; }

[ -x "$BIN" ] || fail "missing binary: $BIN (run cargo build --release)"
[ -f "$MIL" ] || fail "missing Layer 20 MIL: $MIL"
[ -f "$LAYER_DIR/weights/weight.bin" ] || fail "missing Layer 20 weights: $LAYER_DIR/weights/weight.bin"
mkdir -p "$CACHE_ROOT" || fail "cannot create $CACHE_ROOT"

MIL_SHA=$(shasum -a 256 "$MIL" | awk '{print $1}')
echo "M1 Layer 20 spike — Route B (native e5rt, compact weights, durable bundle cache)"
echo "  MIL: $MIL"
echo "  sha256: $MIL_SHA"
echo "  floor: ${FLOOR_S}s   RSS limit: ${RSS_LIMIT_MB} MB   parity >= ${MIN_CORR}"

run_timed() {
  label=$1; shift
  log="$CACHE_ROOT/${label}.time"
  out="$CACHE_ROOT/${label}.out"
  : > "$log"
  /usr/bin/time -l "$@" > "$out" 2> "$log"
  rc=$?
  wall=$(awk '$2 == "real" {print $1; exit}' "$log")
  rss=$(awk '/maximum resident set size/ {print $1; exit}' "$log")
  peak=$(awk '/peak memory footprint/ {print $1; exit}' "$log")
  [ -n "$wall" ] || wall=0
  [ -n "$rss" ] || rss=0
  [ -n "$peak" ] || peak=0
  echo "$rc $wall $rss $peak"
}

echo "[B1] cold build of durable Layer 20 e5 bundle cache"
rm -rf "$E5_CACHE"
read -r rc_cold wall_cold rss_cold peak_cold <<EOF
$(run_timed "route_b_cold" env ESP_KEEP_CACHE=1 "$BIN" tribrain m1 --mil "$MIL" --cache-dir "$E5_CACHE" --steps "$STEPS" --out "$CACHE_ROOT/cold.f16")
EOF
if [ "$rc_cold" != 0 ]; then
  echo "  cold failed rc=$rc_cold"
  tail -n 8 "$CACHE_ROOT/route_b_cold.time" >&2
  cat "$CACHE_ROOT/route_b_cold.out" >&2 || true
  fail "Route B cold compile failed"
fi
echo "  cold: wall=${wall_cold}s maxrss=$((rss_cold / 1024)) KB"

echo "[B2] warm scored run from durable cache"
read -r rc_warm wall_b rss_b peak_b <<EOF
$(run_timed "route_b_warm" env ESP_KEEP_CACHE=1 "$BIN" tribrain m1 --mil "$MIL" --cache-dir "$E5_CACHE" --steps "$STEPS" --out "$CACHE_ROOT/route_b.f16")
EOF
if [ "$rc_warm" != 0 ]; then
  echo "  warm failed rc=$rc_warm"
  tail -n 8 "$CACHE_ROOT/route_b_warm.time" >&2
  cat "$CACHE_ROOT/route_b_warm.out" >&2 || true
  fail "Route B warm run failed"
fi
rss_b_mb=$(awk -v b="$rss_b" 'BEGIN {printf "%.2f", b/1048576}')
peak_b_mb=$(awk -v b="$peak_b" 'BEGIN {printf "%.2f", b/1048576}')
echo "  warm: wall=${wall_b}s maxrss=${rss_b_mb} MB (peak footprint ${peak_b_mb} MB)"
cat "$CACHE_ROOT/route_b_warm.out" | sed -n '1,22p'

echo "[B3] independent fresh reference run + numeric parity"
rm -rf "$REF_CACHE"
read -r rc_ref wall_ref rss_ref peak_ref <<EOF
$(run_timed "reference" env ESP_KEEP_CACHE=1 "$BIN" tribrain m1 --mil "$MIL" --cache-dir "$REF_CACHE" --steps "$STEPS" --out "$CACHE_ROOT/reference.f16")
EOF
if [ "$rc_ref" != 0 ]; then
  echo "  reference failed rc=$rc_ref"
  cat "$CACHE_ROOT/reference.out" >&2 || true
  fail "reference compile failed"
fi
if ! "$BIN" tribrain parity --a "$CACHE_ROOT/reference.f16" --b "$CACHE_ROOT/route_b.f16" --min-corr "$MIN_CORR" > "$CACHE_ROOT/parity.json"; then
  cat "$CACHE_ROOT/parity.json" >&2 || true
  fail "numeric parity gate failed"
fi
cat "$CACHE_ROOT/parity.json"
corr=$(sed -n 's/.*"corr": *\([^,}]*\).*/\1/p' "$CACHE_ROOT/parity.json" | head -1)
[ -n "$corr" ] || fail "missing parity corr"

gate_ok=$(awk -v w="$wall_b" -v r="$rss_b_mb" -v f="$FLOOR_S" -v m="$RSS_LIMIT_MB" -v c="$corr" -v mc="$MIN_CORR" \
  'BEGIN {print (w <= f && r <= m && c >= mc) ? 1 : 0}')
ts=$(date -u +%Y-%m-%dT%H:%M:%SZ)
status="fail"; [ "$gate_ok" = 1 ] && status="locked"
cat > "$RECEIPT" <<EOF
{
  "schema": "tribrain.m1.receipt.v2",
  "ts": "$ts",
  "layer": 20,
  "layer_dir": "$LAYER_DIR",
  "mil": "$MIL",
  "mil_sha256": "$MIL_SHA",
  "floor_s": $FLOOR_S,
  "rss_limit_mb": $RSS_LIMIT_MB,
  "min_corr": $MIN_CORR,
  "steps": $STEPS,
  "route_a_dropped": true,
  "route_a_reason": "host fold e5_compiler_compile->11, dense buffer truncated, RSS >1 GB",
  "route_b_native_e5rt_warm": {
    "ok": $([ "$gate_ok" = 1 ] && echo true || echo false),
    "cold_wall_s": $wall_cold,
    "wall_s": $wall_b,
    "max_rss_mb": $rss_b_mb,
    "max_rss_bytes": $rss_b,
    "peak_footprint_mb": $peak_b_mb,
    "cache_dir": "$E5_CACHE"
  },
  "parity": {
    "corr": $corr,
    "min_corr": $MIN_CORR,
    "reference_cache": "$REF_CACHE"
  },
  "locked_route": "$([ "$gate_ok" = 1 ] && echo B || echo '')",
  "status": "$status"
}
EOF

echo
echo "M1 result:"
echo "  B: wall=${wall_b}s maxrss=${rss_b_mb} MB corr=${corr} ok=$gate_ok"
echo "  locked route: $([ "$gate_ok" = 1 ] && echo B || echo NONE)"
echo "  receipt: $RECEIPT"
if [ "$gate_ok" != 1 ]; then
  fail "Route B did not pass all gates"
fi
exit 0
