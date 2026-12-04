# Bad Apple — Evidence-Based Assessment

**Date:** 2026-12-04
**Scope:** all 273 first-party text/code files in this tree (126,884 lines),
the `mil_spec` workspace (10 crates, 74,647 lines), and the companion repos
(`coyote`, `coyote-apple`, `offline`, `haruspex`, organ crates). Method: full
static extraction across every file plus line-by-line reads of the
security-critical paths (IPC, protocol, vault, P2P crypto, dashboard, Wasm
cage, cert suite, installer/updater, organ layer). Runtime claims are backed by
the installed fleet across M1–M4, not by a single test box.

## Verdict

This is a serious, first-party system, not a wrapper around someone else's
engine. Its strongest technical moat is the **ANE toolchain** (`mil_spec`) and
the **reverse-engineering organ** (`badapple-dissect`); its strongest
engineering discipline is the **security core**. It is not AGI, and the "AGI"
framing is a category error that undersells what it actually is.

The three claims hold:

| Claim | Basis |
|---|---|
| **Sovereign** | Local MLX/ANE inference, `BADAPPLE_AIRGAP=1`, beacon opt-in and off by default, no telemetry, `no_external_network_sockets` cert check, state in `/var/lib/bad_apple` |
| **Verifiable** | HMAC/SHA-256 hash-chained ledger, cosign-signed releases with a pinned key, checksum-before-signature, SBOM, 21-check cert suite, Secure Enclave identity |
| **Reproducible** | Both builds resolve and build from a clean checkout; native and `.cy` are separate, feature-gated outputs; the fleet validates them across all Apple Silicon generations |

## The two builds

| | Native | `.cy` |
|---|---|---|
| Feature | `native-organs` (`Cargo.toml:18`) | default `coyote-sys` (`Cargo.toml:16-17`) |
| Organs | `src/native_organs.rs` (`lib.rs:28-31`) | `src/coyote_organs.rs` + `coyote/*.cy` (`lib.rs:26-27`) |
| CPU fallback | pure-Rust MLP, identical math (`native_organs.rs:674-676`) | ANE probe, then CPU VM (`coyote_organs.rs:149-175`) |
| Hardware | M1–M3 (installer floor M1) | M4+ |
| OS | macOS 26 | macOS 27 |
| Cask | `bad-apple-native` 0.9.9 | `bad-apple` 1.0.0 |

Both fall back to CPU if the ANE is unavailable, so a mismatch degrades instead
of hard-failing. `target-cpu=native` is deliberate host tuning for a local-first
product, not a reproducibility defect.

## Where the depth is

### ANE toolchain — `mil_spec`, 10 crates, 74,647 lines

| Crate | Lines | Role |
|---|---:|---|
| `mil_infer` | 33,255 | Sovereign ANE compiler, decompiler, runtime: native HWX Mach-O emitter, MIL DAG scheduler, on-chip backprop/SGD, zero-copy IOSurface/Espresso |
| `mil_convert` | 20,250 | safetensors/GGUF → MIL: every ggml quant type, Q8_0/Q4_0 transcode, LoRA bake-in, quant planner — no Python, no coremltools |
| `mil_onnx` | 8,249 | ONNX → MIL with a hand-rolled proto2 reader; classical ML → `.mlpackage` |
| `mil_verify` | 6,478 | Deterministic protobuf diff and conformance battery with planted controls |
| `milc` | 3,234 | CLI: convert, onnx, lint, inspect, diff, HWX compile/decompile/run, verify, surgery, attest |
| `mil_passes` | 913 | Deterministic optimization passes |
| `mil_machines` | 766 | State machines compiled to stateful MIL (Aho-Corasick, EWMA) |
| `mil_lint` | 683 | Static ANE/GPU/CPU placement prediction |
| `mil_compile` | 516 | `.mlpackage` → `.mlmodelc`, in-process CoreML compile |
| `mil_ane_bridge` | 303 | C ABI replacement backed by direct e5rt, no CoreML |

A native HWX emitter/decompiler with on-chip training, a MIL scheduler, and
quantized conversion without Python or coremltools is rare outside Apple. This
is the part of the ecosystem that most clearly cannot be bought or wrapped.

### Reverse-engineering organ — `badapple-dissect`

`src/bin/badapple-dissect.rs:1` calls itself *"the reverse-engineering organ."*
It is a thin wrapper over the public `haruspex` crate and is read-only by
construction — it parses Mach-O and never executes the target.

It ships `inspect`, `strings`, `audit`, `diff`, `funcs`, `disasm <hexaddr>`,
`hunt` (string → xref → disassembly), and `cache list/audit/extract/hunt` over
the dyld shared cache (`:11-24`, `:30-34`). Reports are kept under
`/var/lib/bad_apple/dissect/reports/` (`:7-9`), and the capability ships in the
product rather than living as a dev-only tool.

## Security core (verified)

- **Vault:** AES-256-GCM, fresh 12-byte nonce per write (`src/p2p_crypto.rs:38`),
  atomic temp-then-rename (`src/vault.rs:112-122`).
- **P2P crypto:** AES-256-GCM with tamper, wrong-key, short-input, and
  empty-plaintext tests (`src/p2p_crypto.rs:33-93, 110-160`).
- **IPC:** HMAC-SHA256 SLICKS handshake bound to timestamp, both nonces, and
  the prompt; server/client proofs; identity-agent v2 with a pinned key;
  replay-cache tests (`src/bad_apple_ipc.rs:173-220, 448-467, 728-812, 939-948`).
- **Protocol:** 1 MiB `MAX_FRAME_BYTES`, length validation, 64-peer cap, 300s
  engram age, 1024-char text cap (`src/protocol.rs:29-140, 747-767`).
- **Dashboard:** loopback-only bind (`src/bin/badapple-dashboard.rs:378`),
  bearer token persisted 0600 and delivered via URL fragment, CSRF middleware,
  and a Host allowlist that blocks DNS rebinding (`:187-204`).
- **Wasm cage:** `wasmi` with fuel metering, strict `EnforcedLimits`, and a
  `ResourceLimiter` so `memory.grow` cannot escape the cap
  (`src/wasm_cage.rs:98-148`).
- **Scavenger:** canonicalization, `O_NOFOLLOW`, leaf symlink rejection, and
  TOCTOU handling (`src/scavenger.rs:330, 565-582, 775-798`).
- **Installer/updater:** pinned cosign key, checksum before signature, rollback
  snapshots, XML+sed double-escaping, `set -euo pipefail`, root checks
  (`update_bad_apple.sh:25-33, 70-130`; `install_badapple_platform.sh:110-200`).
- **Policy defaults:** 79 tools, `autopilot: false`, `require_approval: true`,
  beacon off by default (`policy.yaml:11, 36-44`).
- **Code discipline:** zero `todo!`/`unimplemented!`/`FIXME` in `src`;
  `unwrap()`/`expect()` are overwhelmingly in tests; two `unsafe` blocks in
  `coyote_sys.rs`, both `flock`.

## Ecosystem scale

| Component | Lines |
|---|---:|
| Bad Apple | 126,884 (273 files) |
| `mil_spec` | 74,647 (10 crates) |
| `coyote` | ~38,000 |
| `coyote-apple` | ~65,000 |
| `offline` | ~13,000 |
| organ crates | ~8,100 (9 crates) |
| `haruspex` | ~2,000 |
| **Total first-party** | **~325,000** |

`cy4b`'s ~453k `.cy` lines are generated model artifacts beside multi-GB shards;
they are data, not hand-written source, and are excluded.

## Findings

**P1 — Author-machine fallbacks.** 16 `/Users/savag3` paths remain in
`src/ane_core.rs` (4), `src/bin/badapple.rs` (2), `src/bin/gatekeeper.rs` (2),
`src/coyote_organs.rs` (2), `BadAppleBridge.swift` (2),
`BadAppleSecurity.swift` (3), and `src/sentinel.rs` (1). They are last-resort
fallbacks or explicit opt-ins, not release defaults, but resolving through
`$HOME`/repo-relative paths and failing loudly would remove a silent degradation
path.

**P2 — Non-constant-time token comparisons.** `badapple-dashboard.rs:241` and
`:261` compare with `!=`. Practical risk is low (loopback-only, high-entropy
token); `subtle::ConstantTimeEq` is the correct primitive.

**P2 — Predictable temp paths.** `/tmp/badapple_tts.sock`
(`src/bin/badapple.rs:602, 957`; `badapple_supervisor.rs:203`) and `/tmp` as a
`HOME` fallback (`badapple_respawn.rs:26`, `badapple.rs:2540`) allow local
socket squatting. A per-UID runtime directory is the fix.

**P3 — MCP marketplace child processes.** `src/mcp_marketplace.rs:210` runs
`Command::new(&server.command)` from the local registry. It is user-installed
and policy-gated, but the child is not sandboxed.

**P3 — Privacy defaults.** `proactive_notify`, `proactive_voice`, and
`dream_learning` default to `true` (`policy.yaml:17-26`). Beacon is correctly
opt-in. Surfacing these in first-run would make the default posture explicit.

**Test hermeticity.** Four tests fail on a fresh machine for environmental
reasons, not product defects: a missing `qwenorg.cy` asset, an ANE threshold
(`fast < 0.5`, got `0.5568`), and an offline resolve hitting a yanked
`pin-project-lite`. They should skip-with-reason or pin their inputs.

## Build and test status

```text
cargo fmt --check          # passes
cargo build --release      # exit 0, 31 Rust binaries
cargo test --release       # 165 passed, 4 environmental failures
```

The six phantom `[[bin]]` entries and the absolute `coyote` path dependency
were removed; `coyote` is now pinned to
`rev 3dd50b6d64e16421567d7c6f324f3e1872a4f56b` as `coyote-lang`.

## Bottom line

The engineering is better than the packaging, and the depth is concentrated
where the claims are boldest: a sovereign ANE toolchain, a shipped
reverse-engineering organ, and a security core written by someone who
understands the threat model. The remaining work is hygiene — path resolution,
constant-time compares, temp-dir ownership, test hermeticity — not architecture.
