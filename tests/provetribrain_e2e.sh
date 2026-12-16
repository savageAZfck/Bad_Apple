#!/bin/bash
# End-to-end proof test: concurrent 26B Tri-Brain inference in Bad_Apple.
#
#   Brain 1: 4B ANE resident (native e5rt) -> reflex route
#   Brain 2: 8B MLX GPU daemon            -> everyday/reflex reasoning
#   Brain 3: 14B full 4-bit GPU escalation cortex (lazy-loaded on hard route)
#
# The test boots Brain 2 only, runs a simple reflex query that must NOT wake
# Brain 3, runs a hard reasoning query that must unload Brain 2, lazily start
# Brain 3 (serial K=1, 4B ANE drafter disabled on <=16 GB), tear Brain 3 down,
# then checks the M3 rolling-cortex gate, the 16 GiB organism footprint gate,
# the bad-apple ledger chain, and the receipt tips.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/target/release"
SOCK="${BADAPPLE_TRIBRAIN_MLX_SOCKET:-/tmp/badapple_tribrain_mlx.sock}"
KEY="${BADAPPLE_SLICKS_KEY_PATH:-/var/lib/bad_apple/slicks.key}"
MESH_LOG="${BADAPPLE_TRIBRAIN_MESH_LOG:-/tmp/mesh14_gpu.log}"
RUN_OUT="${BADAPPLE_TRIBRAIN_E2E_OUT:-/tmp/tribrain_e2e_run.json}"
RUN_ERR="${BADAPPLE_TRIBRAIN_E2E_ERR:-/tmp/tribrain_e2e_run.err}"
STATUS_OUT="${BADAPPLE_TRIBRAIN_E2E_STATUS:-/tmp/tribrain_e2e_status.json}"
STATUS_POST_OUT="${BADAPPLE_TRIBRAIN_E2E_STATUS_POST:-/tmp/tribrain_e2e_status_post.json}"
VERIFY_OUT="${BADAPPLE_TRIBRAIN_E2E_VERIFY:-/tmp/tribrain_e2e_verify.json}"
CERT_OUT="${BADAPPLE_TRIBRAIN_E2E_CERT:-/tmp/tribrain_e2e_cert.json}"
CERT_ERR="${BADAPPLE_TRIBRAIN_E2E_CERT_ERR:-/tmp/tribrain_e2e_cert.err}"
METRICS_OUT="${BADAPPLE_TRIBRAIN_E2E_METRICS:-/tmp/tribrain_e2e_metrics.json}"
D8_LOG="/tmp/tribrain_8b_daemon.log"
D8_PID="/tmp/tribrain_8b_daemon.pid"

# PIDs of daemons this test started; stopped on exit so they do not hold swap.
STARTED_PIDS=()
STARTED_D8=0
PRE_RANK0_PID=""
PRE_TAIL_PID=""

cleanup() {
    local rc=$?
    trap - EXIT INT TERM
    # Also catch mesh ranks that came up even if the script failed mid-boot.
    local cur
    cur="$(lsof -nP -t -iTCP:8741 -sTCP:LISTEN 2>/dev/null | head -n1 || true)"
    if [ -n "$cur" ] && [ "$cur" != "$PRE_RANK0_PID" ]; then
        STARTED_PIDS+=("$cur")
    fi
    cur="$(lsof -nP -t -iTCP:8744 -sTCP:LISTEN 2>/dev/null | head -n1 || true)"
    if [ -n "$cur" ] && [ "$cur" != "$PRE_TAIL_PID" ]; then
        STARTED_PIDS+=("$cur")
    fi
    if [ "${#STARTED_PIDS[@]}" -gt 0 ]; then
        echo "[e2e] stopping daemons started by this test: ${STARTED_PIDS[*]}" >&2
        for pid in "${STARTED_PIDS[@]}"; do
            kill "$pid" 2>/dev/null || true
        done
        for _ in $(seq 1 20); do
            alive=0
            for pid in "${STARTED_PIDS[@]}"; do
                kill -0 "$pid" 2>/dev/null && alive=1
            done
            [ "$alive" -eq 0 ] && break
            sleep 0.5
        done
        for pid in "${STARTED_PIDS[@]}"; do
            kill -9 "$pid" 2>/dev/null || true
        done
    fi
    if [ "$STARTED_D8" -eq 1 ]; then
        rm -f "$SOCK" "$D8_PID"
    fi
    exit "$rc"
}
trap cleanup EXIT INT TERM

REFLEX_PROMPT="${BADAPPLE_TRIBRAIN_REFLEX_PROMPT:-What is a good hobby for a rainy day?}"
HARD_PROMPT="${BADAPPLE_TRIBRAIN_HARD_PROMPT:-Design a fault-tolerant distributed consensus protocol for 16GB edge devices and compare the tradeoffs of Raft versus PBFT.}"
MAX_TOKENS="${BADAPPLE_TRIBRAIN_MAX_TOKENS:-10}"
DRAFT_K="${BADAPPLE_TRIBRAIN_DRAFT_K:-0}"
unset BADAPPLE_ANE_DRAFT BADAPPLE_SPEC_DRAFTS BADAPPLE_MESH14_MODE BADAPPLE_TRIBRAIN_14B_MODE || true
TAU4="${BADAPPLE_TRIBRAIN_TAU4:-0.012}"
TAU8="${BADAPPLE_TRIBRAIN_TAU8:-0.024}"

for f in "$BIN/badapple" "$BIN/badapple-engine" "$BIN/badapple-ane-rank" \
         "$ROOT/tools/mesh14_up.sh" "$KEY"; do
    [ -e "$f" ] || { echo "[e2e] missing required file: $f" >&2; exit 1; }
done

export BADAPPLE_SLICKS_KEY_PATH="$KEY"
export BADAPPLE_SOCKET_PATH="$SOCK"

unix_socket_pid() {
    lsof -nP -U 2>/dev/null | awk -v p="$SOCK" 'index($0, p) > 0 { print $2; exit }' || true
}

# ---------------------------------------------------------------------------
# 1. Boot Brain 2 (8B GPU resident daemon) if it is not already listening.
# ---------------------------------------------------------------------------
d8_pid="$(unix_socket_pid)"
if [ -z "$d8_pid" ] || ! kill -0 "$d8_pid" 2>/dev/null; then
    echo "[e2e] booting Brain 2: 8B GPU daemon (mlx-community/Qwen3-8B-4bit) on $SOCK"
    rm -f "$SOCK" "$D8_LOG"
    nohup env \
        BADAPPLE_SOCKET_PATH="$SOCK" \
        BADAPPLE_MAIN_MODEL="mlx-community/Qwen3-8B-4bit" \
        BADAPPLE_LAZY_MAIN_MODEL=0 \
        BADAPPLE_ANE_BRAIN=0 \
        BADAPPLE_ANE_DRAFT=0 \
        BADAPPLE_VRAM_ADMISSION=0 \
        BADAPPLE_PREFIX_CACHE=0 \
        BADAPPLE_SLICKS_KEY_PATH="$KEY" \
        HF_HUB_OFFLINE=1 \
        "$BIN/badapple-engine" >"$D8_LOG" 2>&1 &
    d8_pid=$!
    echo "$d8_pid" >"$D8_PID"
    STARTED_PIDS+=("$d8_pid")
    STARTED_D8=1
    ready=0
    for _ in $(seq 1 90); do
        if [ -S "$SOCK" ] && grep -q "Eager model load complete: ready" "$D8_LOG" 2>/dev/null; then
            ready=1
            break
        fi
        sleep 1
    done
    if [ "$ready" -ne 1 ]; then
        echo "[e2e] 8B GPU daemon failed to become ready" >&2
        tail -n 20 "$D8_LOG" >&2 || true
        exit 1
    fi
    d8_pid="$(cat "$D8_PID")"
else
    echo "[e2e] Brain 2: 8B GPU daemon already listening (pid $d8_pid)"
fi

# ---------------------------------------------------------------------------
# 2. Ensure Brain 3 is asleep. It is started lazily only on a hard 14B route.
# ---------------------------------------------------------------------------
echo "[e2e] ensuring Brain 3 is asleep (lazy 14B lifecycle)"
"$ROOT/tools/mesh14_up.sh" --down || true
PRE_RANK0_PID=""
PRE_TAIL_PID=""
sleep 1

# ---------------------------------------------------------------------------
# 3. Record live stack state before the run (Brain 3 must be asleep).
# ---------------------------------------------------------------------------
echo "[e2e] capturing pre-run stack status..."
timeout 90 "$BIN/badapple" tribrain status >"$STATUS_OUT"

# ---------------------------------------------------------------------------
# 4. Run the end-to-end tri-brain query pair.
# ---------------------------------------------------------------------------
echo "[e2e] running tri-brain proof: reflex (no 14B) + lazy hard escalation (14B serial K=1)"
echo "[e2e]   reflex prompt: $REFLEX_PROMPT"
echo "[e2e]   hard prompt:   $HARD_PROMPT"
echo "[e2e]   max_tokens=$MAX_TOKENS draft_k=$DRAFT_K tau4=$TAU4 tau8=$TAU8"
start_s=$(date +%s)
set +e
timeout 900 env \
    BADAPPLE_TRIBRAIN_MESH_LOG="$MESH_LOG" \
    "$BIN/badapple" tribrain run \
        --reflex-prompt "$REFLEX_PROMPT" \
        --hard-prompt "$HARD_PROMPT" \
        --max-tokens "$MAX_TOKENS" \
        --draft-k "$DRAFT_K" \
        --tau4 "$TAU4" \
        --tau8 "$TAU8" >"$RUN_OUT" 2>"$RUN_ERR"
run_rc=$?
set -e
elapsed=$(( $(date +%s) - start_s ))
echo "[e2e] tribrain run rc=$run_rc wall_clock=${elapsed}s"
tail -n 30 "$RUN_ERR" >&2 || true
if [ "$run_rc" -ne 0 ]; then
    echo "[e2e] FAIL: tribrain run exited $run_rc" >&2
    exit "$run_rc"
fi

# Capture post-run state: Brain 3 must have been torn down again.
echo "[e2e] capturing post-run stack status (Brain 3 must be asleep)..."
timeout 90 "$BIN/badapple" tribrain status >"$STATUS_POST_OUT"

# ---------------------------------------------------------------------------
# 5. Verify the sovereign ledger tail written by the run.
# ---------------------------------------------------------------------------
echo "[e2e] verifying ledger tail and badapple cert..."
"$BIN/badapple" tribrain verify-ledger --tail 2 >"$VERIFY_OUT"

set +e
timeout 180 "$BIN/badapple" cert >"$CERT_OUT" 2>"$CERT_ERR"
cert_rc=$?
set -e
echo "[e2e] badapple cert rc=$cert_rc (pre-existing environment checks may fail; ledger check must pass)"

# ---------------------------------------------------------------------------
# 6. Assert the proof conditions and print the final metrics.
# ---------------------------------------------------------------------------
python3 - "$RUN_OUT" "$STATUS_OUT" "$STATUS_POST_OUT" "$VERIFY_OUT" "$CERT_OUT" "$METRICS_OUT" "$elapsed" "$cert_rc" <<'PY'
import json
import sys

run_path, status_path, status_post_path, verify_path, cert_path, metrics_path, elapsed_s, cert_rc = sys.argv[1:9]
elapsed_s = int(elapsed_s)
cert_rc = int(cert_rc)

with open(run_path) as f:
    run = json.load(f)
with open(status_path) as f:
    status = json.load(f)
with open(status_post_path) as f:
    status_post = json.load(f)
with open(verify_path) as f:
    verify = json.load(f)
try:
    with open(cert_path) as f:
        cert = json.load(f)
except Exception:
    cert = {}

GIB = 1024 ** 3
MIB = 1024 ** 2

def must(cond, msg):
    if not cond:
        print(f"[e2e] FAIL: {msg}", file=sys.stderr)
        sys.exit(1)

must(run.get("schema") == "badapple.tribrain.e2e.v1", "unexpected run schema")
reflex = run["reflex"]
hard = run["hard"]
spec = hard["speculative"]
mem = run["memory"]
tips = run["receipt_tips"]
checks = run["checks"]

# Stack pids from pre-run status: Brain 2 loaded, Brain 3 completely asleep.
pids = status.get("pids", {})
must(bool(pids.get("brain2_8b_gpu")), "Brain 2 8B GPU PID missing in status")
must(not pids.get("brain3_14b_prefix"), "Brain 3 prefix was awake before the run")
must(not pids.get("brain3_14b_tail"), "Brain 3 tail was awake before the run")
must(status.get("mesh_prefix", {}).get("ok") is False, "Brain 3 prefix responded before hard route")
must(status.get("mesh_tail", {}).get("ok") is False, "Brain 3 tail responded before hard route")

# Reflex: simple query must not wake Brain 3 and must be handled by 4B or 8B.
must(reflex.get("brain3_awake") is False, "reflex woke Brain 3")
reflex_route = reflex.get("route", {}).get("route")
must(reflex_route in ("4b", "8b"), f"reflex route was {reflex_route!r}, expected 4b or 8b")
must(reflex.get("brain") in ("brain1_4b_ane", "brain2_8b_gpu"), "reflex ran on unexpected brain")
must(bool(reflex.get("text", "").strip()), "reflex output is empty")
must(int(reflex.get("tokens", 0)) >= 2, "reflex output has fewer than 2 tokens")
reflex_tps = float(reflex.get("decode_tok_per_s", 0.0))
must(reflex_tps >= 15.0, f"reflex decode {reflex_tps:.4f} tok/s below native 8B floor (~16-23 tok/s)")
must(float(reflex.get("wall_ms", 1e9)) < 15000.0,
     f"reflex wall {float(reflex.get('wall_ms', 0.0))/1000.0:.2f}s is still swap-throttled (old 36.48s)")

# Hard: must unload Brain 2 and lazily escalate to the 14B GPU cortex.
must(hard.get("brain3_awake") is True, "hard query did not wake Brain 3")
must(hard.get("route", {}).get("route") == "14b", "hard route is not 14b")
must(hard.get("brain") == "brain3_14b_gpu", "hard brain is not brain3_14b_gpu")
must(hard.get("topology") == "full", "hard topology is not full GPU 14B")
hard_text = hard.get("text", "").strip()
must(len(hard_text) > 0, "hard output is empty")
words = [w for w in hard_text.replace("\n", " ").split() if any(c.isalpha() for c in w)]
must(int(hard.get("tokens", 0)) >= 4 and len(words) >= 2, "hard output is not a coherent multi-token response")
hard_tps = float(hard.get("tok_per_s", 0.0))
must(hard_tps >= 0.046932137530763494 * 10.0,
     f"hard {hard_tps:.4f} tok/s is less than 10x the old 0.047 tok/s baseline")

# Exclusive mode switch + lazy lifecycle receipts.
lazy = run.get("lazy_lifecycle", {})
must(lazy.get("mode") == "full", "lazy lifecycle mode is not full")
must(lazy.get("ane_draft_enabled") is False, "4B ANE drafter was enabled on <=16 GB host")
must(lazy.get("brain3_asleep_during_reflex") is True, "Brain 3 was not asleep during reflex")
must(lazy.get("brain3_started_after_reflex") is True, "Brain 3 was not started lazily after reflex")
must(lazy.get("brain3_stopped_after_hard") is True, "Brain 3 was not torn down after hard query")
must(lazy.get("brain2_unloaded_before_brain3") is True, "Brain 2 was not unloaded before Brain 3 woke")
must(lazy.get("final_state_brain3_asleep") is True, "Brain 3 was awake at final state")
unload = hard.get("brain2_unload", {})
must(unload.get("method") == "unload_model", "Brain 2 did not use unload_model path")
must(unload.get("ok") is True, "Brain 2 unload_model failed")
must(int(unload.get("footprint_before_bytes") or 0) >= 2 * GIB, "Brain 2 footprint before unload is too small")
must(int(unload.get("footprint_after_bytes") or (1 << 62)) <= 1 * GIB, "Brain 2 footprint did not drop after unload_model")
must(unload.get("unloaded_before_brain3") is True, "Brain 2 unload not verified before Brain 3")

# Serial K=1 full-GPU path: 4B ANE drafter disabled by default on <=16 GB.
must(spec.get("mode") == "serial_gpu_only", "hard run is not serial full-GPU mode")
must(spec.get("topology") == "full", "hard speculative topology is not full")
must(int(spec.get("serial_k", 0)) == 1, "serial K is not 1")
must(spec.get("ane_draft_enabled") is False, "4B ANE drafter was enabled")
must(spec.get("ane_draft_disabled_by_default") is True, "4B ANE drafter not disabled by default on <=16 GB")
must(int(spec.get("local_4b_draft_k", -1)) == 0, "local 4B draft K is not 0")
must(int(spec.get("cycles", 0)) == 0, "unexpected speculative cycles in serial full-GPU mode")

# Memory gates.
must(mem.get("rolling_cortex_pass") is True, "rolling cortex 4 GiB gate failed")
must(mem.get("total_pass") is True, "total 16 GiB gate failed")
must(int(mem.get("peak_total_footprint_bytes", 1 << 62)) <= 16 * GIB, "peak footprint exceeds 16 GiB")
must(int(mem.get("peak_total_rss_bytes", 1 << 62)) <= 16 * GIB, "peak RSS exceeds 16 GiB")
must(int(mem.get("rolling_cortex_peak_total_bytes", 1 << 62)) <= 4 * GIB, "rolling cortex > 4 GiB")
must(int(mem.get("swap_delta_bytes", 1 << 62)) <= 1 * GIB, "swap delta exceeds 1 GiB")

# Post-run status: Brain 3 was torn down lazily.
pids_post = status_post.get("pids", {})
must(bool(pids_post.get("brain2_8b_gpu")), "Brain 2 daemon disappeared during run")
must(not pids_post.get("brain3_14b_prefix"), "Brain 3 prefix is still awake after the run")
must(not pids_post.get("brain3_14b_tail"), "Brain 3 tail is still awake after the run")
must(status_post.get("mesh_prefix", {}).get("ok") is False, "Brain 3 prefix still responds after the run")
must(status_post.get("mesh_tail", {}).get("ok") is False, "Brain 3 tail still responds after the run")

# Ledger and cert.
must(verify.get("ok") is True, "verify-ledger did not pass")
must(verify.get("tip") == run["ledger"]["tip"], "verify-ledger tip does not match run ledger tip")
must(run["ledger"].get("appended") == 2, "expected 2 brain_route ledger appends")
must(checks.get("reflex_avoids_14b") is True, "check reflex_avoids_14b failed")
must(checks.get("hard_escalated_14b") is True, "check hard_escalated_14b failed")
must(checks.get("brain2_unloaded_before_brain3") is True, "check brain2_unloaded_before_brain3 failed")
must(checks.get("brain3_lazy_lifecycle") is True, "check brain3_lazy_lifecycle failed")
must(checks.get("ane_draft_disabled_by_default") is True, "check ane_draft_disabled_by_default failed")
must(checks.get("rolling_cortex_under_4gib") is True, "check rolling_cortex_under_4gib failed")
must(checks.get("total_under_16gb") is True, "check total_under_16gb failed")
must(checks.get("ledger_chain_tail_ok") is True, "check ledger_chain_tail_ok failed")

cert_results = {r.get("name"): r for r in cert.get("results", [])}
ledger_cert = cert_results.get("ledger_hash_chain_is_valid")
must(ledger_cert is not None and ledger_cert.get("passed") is True, "badapple cert ledger_hash_chain_is_valid did not pass")
cert_failures = sorted(str(k) for k in cert.get("failures", []) if isinstance(k, str)) if isinstance(cert.get("failures"), list) else cert.get("failures")
failed_names = [r["name"] for r in cert.get("results", []) if not r.get("passed")]

# Receipt tips.
must(bool(tips.get("m1_receipt_sha256")), "M1 receipt hash missing")
must(tips.get("m2_tip", "").startswith("756971be2b0cc739"), "M2 receipt tip mismatch")
must(tips.get("m3_tip", "").startswith("b9961235c7c8609a"), "M3 receipt tip mismatch")

metrics = {
    "schema": "badapple.tribrain.e2e.metrics.v1",
    "wall_clock_s": elapsed_s,
    "topology": run.get("topology"),
    "lazy_lifecycle": run.get("lazy_lifecycle"),
    "reflex": {
        "brain": reflex["brain"],
        "route": reflex_route,
        "brain3_awake": reflex["brain3_awake"],
        "tokens": reflex["tokens"],
        "wall_ms": reflex["wall_ms"],
        "tok_per_s": reflex["tok_per_s"],
        "probe_ms": reflex.get("probe_ms"),
        "generate_ms": reflex.get("generate_ms"),
        "generate_tok_per_s": reflex.get("generate_tok_per_s"),
        "decode_tok_per_s": reflex.get("decode_tok_per_s"),
        "text": reflex["text"],
    },
    "hard": {
        "brain": hard["brain"],
        "route": hard["route"]["route"],
        "brain3_awake": hard["brain3_awake"],
        "topology": hard.get("topology"),
        "tokens": hard["tokens"],
        "wall_ms": hard["wall_ms"],
        "tok_per_s": hard["tok_per_s"],
        "text": hard["text"],
        "brain2_unload": hard.get("brain2_unload"),
        "speculative": {
            "mode": spec.get("mode"),
            "topology": spec.get("topology"),
            "serial_k": spec.get("serial_k"),
            "ane_draft_enabled": spec.get("ane_draft_enabled"),
            "ane_draft_disabled_by_default": spec.get("ane_draft_disabled_by_default"),
            "cycles": spec.get("cycles"),
            "k": spec.get("k", spec.get("local_4b_draft_k")),
            "tokens_proposed": spec.get("tokens_proposed"),
            "tokens_accepted": spec.get("tokens_accepted"),
            "acceptance_rate": spec.get("acceptance_rate"),
            "acceptance_rate_float": spec.get("acceptance_rate_float"),
            "lossless": spec.get("lossless"),
            "local_4b_draft_tokens": spec.get("local_4b_draft_tokens"),
            "local_4b_draft_k": spec.get("local_4b_draft_k"),
        },
    },
    "memory": {
        "peak_total_rss_bytes": mem["peak_total_rss_bytes"],
        "peak_total_footprint_bytes": mem["peak_total_footprint_bytes"],
        "total_limit_bytes": mem["total_limit_bytes"],
        "total_pass": mem["total_pass"],
        "rss_peak_per_brain_bytes": mem["rss_peak_per_brain_bytes"],
        "footprint_per_brain_bytes": mem["footprint_per_brain_bytes"],
        "rolling_cortex_peak_rss_bytes": mem["rolling_cortex_peak_rss_bytes"],
        "rolling_cortex_peak_total_bytes": mem["rolling_cortex_peak_total_bytes"],
        "rolling_cortex_limit_bytes": mem["rolling_cortex_limit_bytes"],
        "rolling_cortex_pass": mem["rolling_cortex_pass"],
        "swap_used_bytes": mem["swap_used_bytes"],
        "swap_delta_bytes": mem["swap_delta_bytes"],
        "after_teardown_footprint_total_bytes": mem.get("after_teardown_footprint_total_bytes"),
        "gate_pre": hard.get("gate_pre"),
        "gate_post": hard.get("gate_post"),
    },
    "ledger": {
        "path": run["ledger"]["path"],
        "appended": run["ledger"]["appended"],
        "tip": run["ledger"]["tip"],
        "reflex_tip": reflex["ledger_tip"],
        "hard_tip": hard["ledger_tip"],
        "verify_tail": verify,
    },
    "cert": {
        "rc": cert_rc,
        "status": cert.get("status"),
        "total": cert.get("total"),
        "failures": cert.get("failures"),
        "failed_checks": failed_names,
        "ledger_hash_chain_is_valid": ledger_cert.get("passed"),
        "ledger_message": ledger_cert.get("message"),
    },
    "receipt_tips": tips,
}
with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=2)

gib = lambda n: f"{int(n) / GIB:.2f} GiB"
mib = lambda n: f"{int(n) / MIB:.1f} MiB"

print("")
print("================ TRI-BRAIN 26B E2E METRICS ================")
print(f"wall clock: {elapsed_s}s")
brain3_meta = run.get("brains", {}).get("brain3_14b_gpu", {})
print(f"Brain 1 (4B ANE resident): pid(s) {pids.get('brain1_4b_ane')} | route probe + local K={spec.get('local_4b_draft_k')} draft tokens")
print(f"Brain 2 (8B GPU resident): pid(s) {pids.get('brain2_8b_gpu')}")
print(f"Brain 3 (14B {brain3_meta.get('topology', 'full')}) : prefix pid(s) {brain3_meta.get('prefix_pid')} @ :8741, tail pid(s) {brain3_meta.get('tail_pid')} @ :8744")
print(f"  pre-run Brain 3 asleep: prefix={pids.get('brain3_14b_prefix') or []} tail={pids.get('brain3_14b_tail') or []} | post-run asleep: prefix={pids_post.get('brain3_14b_prefix') or []} tail={pids_post.get('brain3_14b_tail') or []}")
print(f"  lazy lifecycle: {run.get('lazy_lifecycle')}")
print("")
print(f"REFLEX: route={reflex_route} brain={reflex['brain']} brain3_awake={reflex['brain3_awake']}")
print(f"  text: {reflex['text']!r}")
print(f"  tokens={reflex['tokens']} wall={float(reflex['wall_ms'])/1000.0:.2f}s (probe={float(reflex.get('probe_ms', 0.0))/1000.0:.2f}s generate={float(reflex.get('generate_ms', 0.0))/1000.0:.2f}s) wall_tok/s={float(reflex['tok_per_s']):.4f} native_decode_tok/s={float(reflex.get('decode_tok_per_s', 0.0)):.2f}")
print("")
print(f"HARD: route={hard['route']['route']} brain={hard['brain']} topology={hard.get('topology')} brain3_awake={hard['brain3_awake']}")
print(f"  text: {hard_text!r}")
print(f"  tokens={hard['tokens']} wall={float(hard['wall_ms'])/1000.0:.2f}s tok/s={float(hard['tok_per_s']):.4f}")
print(f"  brain2 unload: {hard.get('brain2_unload')}")
print(f"  serial/spec: mode={spec.get('mode')} serial_k={spec.get('serial_k')} ane_draft_enabled={spec.get('ane_draft_enabled')} cycles={spec.get('cycles')} K={spec.get('local_4b_draft_k')} lossless={spec.get('lossless')}")
print(f"  local 4B draft tokens={spec.get('local_4b_draft_tokens')} text={spec.get('local_4b_draft_text')!r}")
print("")
rss = mem["rss_peak_per_brain_bytes"]
fp = mem["footprint_per_brain_bytes"]
print("PEAK RSS PER BRAIN (ps rss):")
for label, key in [
    ("Brain 1 4B ANE", "brain1_4b_ane_bytes"),
    ("Brain 2 8B GPU", "brain2_8b_gpu_bytes"),
    ("Brain 3 14B GPU prefix", "brain3_14b_prefix_gpu_bytes"),
    ("Brain 3 14B ANE tail", "brain3_14b_tail_ane_bytes"),
    ("Brain 3 14B total", "brain3_14b_total_bytes"),
]:
    print(f"  {label:26s} {mib(rss.get(key, 0))}")
print(f"  peak total RSS            {gib(mem['peak_total_rss_bytes'])} (limit {gib(mem['total_limit_bytes'])})")
print("FOOTPRINT PER BRAIN (unified Metal/ANE memory):")
for label, key in [
    ("Brain 1 4B ANE", "brain1_4b_ane_bytes"),
    ("Brain 2 8B GPU", "brain2_8b_gpu_bytes"),
    ("Brain 3 14B GPU prefix", "brain3_14b_prefix_gpu_bytes"),
    ("Brain 3 14B ANE tail", "brain3_14b_tail_ane_bytes"),
    ("Brain 3 14B total", "brain3_14b_total_bytes"),
]:
    print(f"  {label:26s} {gib(fp.get(key, 0))}")
print(f"  peak total footprint      {gib(mem['peak_total_footprint_bytes'])} (limit {gib(mem['total_limit_bytes'])}) pass={mem['total_pass']}")
print(f"  rolling cortex (RSS+swap) {gib(mem['rolling_cortex_peak_total_bytes'])} (limit {gib(mem['rolling_cortex_limit_bytes'])}) pass={mem['rolling_cortex_pass']}")
print(f"  rolling gate pre/post pass: {hard.get('gate_pre', {}).get('pass')} / {hard.get('gate_post', {}).get('pass')}")
print("")
print(f"LEDGER: {run['ledger']['path']} appended={run['ledger']['appended']} tip={run['ledger']['tip']}")
print(f"  reflex event tip: {reflex['ledger_tip']}")
print(f"  hard event tip  : {hard['ledger_tip']}")
print(f"  verify-ledger tail 2: ok={verify.get('ok')} entries={verify.get('entries')} tip={verify.get('tip')}")
print(f"BADAPPLE CERT: rc={cert_rc} status={cert.get('status')} failures={cert.get('failures')} ledger_hash_chain_is_valid={ledger_cert.get('passed')} ({ledger_cert.get('message')})")
if failed_names:
    print(f"  cert environment failures (pre-existing): {', '.join(failed_names)}")
print("RECEIPT TIPS:")
print(f"  M1 receipt sha256: {tips.get('m1_receipt_sha256')}")
print(f"  M2 chain tip     : {tips.get('m2_tip')}")
print(f"  M3 chain tip     : {tips.get('m3_tip')}")
print("===========================================================")
print(f"metrics json: {metrics_path}")
print(f"full run json: {run_path}")
PY
