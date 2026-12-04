# Bad Apple Architecture

This document describes the structure, data flow, and invariants of the Bad
Apple runtime **as implemented**. It cites the source for each structural
claim. The canonical fact table is [SOURCE_OF_TRUTH.md](SOURCE_OF_TRUTH.md).

## Design principles

- **Cloudless at rest.** No remote inference APIs. The shipped plist sets
  `HF_HUB_OFFLINE=1` (`src/platform/apple_bridge/com.badapple.mlx.plist:88`),
  so the engine loads only cached weights. Downloads are an explicit install
  step (`install_badapple_platform.sh:180-194`).
- **Sovereign state.** Platform state lives under `/var/lib/bad_apple`;
  learned/user state lives under `~/.bad_apple`. Subject-vault DEKs live in
  `~/.bad_apple_keys`, deliberately outside both respawn roots so a revert
  cannot resurrect destroyed keys (`AGENTS.md`).
- **Bounded resources.** The Swift `MemoryGovernor` polls memory pressure and
  unloads optional models; `wasm_cage` meters fuel, memory, and output;
  `policy.yaml` sets per-tool timeouts, output limits, and approvals.
- **Signed IPC and mesh.** CLI traffic uses SLICKS v1 (HMAC-SHA256) or v2
  (ECDSA P-256 via Secure Enclave). Mesh frames are AES-256-GCM encrypted and
  HMAC-SHA256 authenticated (`AGENTS.md`, `src/bad_apple_ipc.rs:19-26`).
- **Machine-specific release build.** The release profile uses `lto`,
  `codegen-units = 1`, and `panic = "abort"` (`Cargo.toml`). However,
  `.cargo/config.toml` also sets `target-cpu=native` and
  `-Wl,-export_dynamic`, so a locally built binary is tuned to the build
  machine and is **not** byte-reproducible. See
  [SOURCE_OF_TRUTH.md](SOURCE_OF_TRUTH.md) §14.

## Component topology

Paths and binaries are verified against the install scripts and `Cargo.toml`.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│  User interfaces                                                              │
│  ├── `badapple` CLI                                      src/bin/badapple.rs  │
│  ├── `Bad Apple.app` menu bar                            BadAppleMenuBar.swift│
│  └── `badapple-dashboard` at http://127.0.0.1:8787      badapple-dashboard.rs │
└───────────────────────────┬─────────────────────────────────────────────────┘
                            │
                            ▼
              /var/run/badapple/substrate.sock   (SLICKS v1/v2)
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  Rust gatekeeper + sidecars                                                   │
│  ├── `gatekeeper` — validates requests and proxies v1/v2 to the engine       │
│  ├── `badapple-mcp` — MCP over stdio, Unix socket, or SSE (opt-in)            │
│  ├── `badapple-p2p` — encrypted P2P sync/model transfer (opt-in)              │
│  ├── `badapple-supervisor` — health and restart budget                        │
│  ├── `badapple-dashboard` — loopback web Control Center (installed by default)│
│  ├── `badapple-sovereign` — independent sealed ledger copy + checkpoints      │
│  ├── `badapple-respawn` — content-addressed snapshots of both state roots     │
│  ├── `badapple-tape` — forensic ring + signed incident bundles                │
│  └── `badapple-bulletin` — signed oversight artifacts                         │
└───────────────────────────┬─────────────────────────────────────────────────┘
                            │ /var/run/badapple/substrate_mlx.sock
                            ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  Swift MLX daemon (`badapple-engine`)                                         │
│  ├── BadAppleMLX — MLX loading, draft model, prefix KV cache                  │
│  ├── BadAppleEngine — prompt handling, tools, RAG, cache                      │
│  ├── BadAppleModelManager — registry, provenance, memory admission            │
│  ├── BadAppleTools — policy enforcement and native tool invocation            │
│  ├── BadAppleCouncil — 14 deterministic seats (`BadAppleCouncil.swift:274`)   │
│  ├── BadAppleSecurity — audit ledger + output firewall                        │
│  ├── BadAppleConversation — chat history and streaming                        │
│  ├── BadAppleWorkspaceWatcher — FSEvents workspace indexing                   │
│  ├── BadAppleSentinel — persistence/network perimeter diffing                 │
│  ├── BadAppleEars / BadAppleASR — opt-in ambient hearing                      │
│  ├── BadAppleAquaHelper — mail/calendar/reminders/messages bridge             │
│  └── BadAppleMenuBar — native menu bar, task board, TTS playback              │
└─────────────────────────────────────────────────────────────────────────────┘
```

`badapple-identity` and `badapple-identity-agent` are **Swift** binaries built
by `src/platform/apple_bridge/build_apple_bridge.sh:83-105`, not Rust
binaries. The stale Rust `[[bin]]` entry for `badapple-identity` was removed
on 2026-12-03; the Swift build still produces the binary.

## Rust source modules

Core runtime (`src/`):

- `lib.rs` — C FFI bridge, public API, unit tests.
- `bad_apple_ipc.rs` — SLICKS frames, replay cache, ledger client.
- `cert.rs` — Rust air-gap certification (22 checks). Note that
  `badapple cert` runs the Coyote suite by default, not this one.
- `config.rs` — centralised `BADAPPLE_*` configuration.
- `automation_cage.rs` / `automation_cage_impl.rs` — declarative filesystem
  policy and the `openat`/`O_NOFOLLOW` sandbox.
- `wasm_cage.rs` — fuel-metered WebAssembly sandbox.
- `mcp.rs` / `mcp_marketplace.rs` — MCP server and local marketplace.
- `mesh_sync.rs` / `p2p_crypto.rs` / `p2p_model.rs` / `protocol.rs` —
  encrypted P2P mesh, model transfer, signed engram fabric.
- `metal_uma.rs` — Metal UMA buffers and safetensors utilities.
- `tensor_brain.rs` — BPE tokenization and embeddings.
- `strategy_library.rs` — **redb**-backed durable strategy cache
  (`strategy_library.rs:4-11`). Earlier docs said Sled; that was wrong.
- `vault.rs` — local key-value secret store.
- `workspace_watcher.rs` — FSEvents workspace watcher.
- `red_team/` — adversarial self-test probes.
- `metrics.rs` / `benchmark.rs` / `ane_core.rs` / `scavenger.rs` / `arena.rs`
  — telemetry, benchmarks, ANE/CoreML artifacts, scavenger, allocator.

Binaries (`src/bin/`):

- `badapple.rs` — main CLI.
- `gatekeeper.rs` — front proxy and request validator.
- `badapple-mcp.rs` — MCP server (`stdio`, `socket`, `sse`).
- `badapple-p2p.rs` — P2P daemon.
- `badapple_supervisor.rs` — health supervisor (note the underscore).
- `badapple-dashboard.rs` — web dashboard.
- `badapple-fetch.rs` / `badapple_fetch_metallib.rs` — artifact and Metal
  cache fetchers.
- `badapple-sovereign.rs` — sealed ledger copy + checkpoints.
- `badapple-ify.rs` — watchdog.
- `badapple-respawn.rs`, `badapple-tape.rs`, `badapple-dissect.rs`,
  `badapple-bulletin.rs` — sidecar organs.
- `badapple-eidolon`, `-escrow`, `-germline`, `-hansard`, `-immune`,
  `-potlatch`, `-reflex`, `-sibyl`, `-tabula`, `-treaty`, `-will`,
  `-witness` — auto-discovered organ binaries.
- `train_gatekeeper.rs` — classifier training.

## Data flow

1. A prompt enters through the `badapple` CLI, the menu bar, or the
   dashboard.
2. The CLI SLICKS-authenticates to `gatekeeper`, which validates the request
   and proxies to `badapple-engine` over
   `/var/run/badapple/substrate_mlx.sock` (`bad_apple_ipc.rs:19-20`,
   `gatekeeper.rs:24`, `:635-681`).
3. The engine loads the active model (shipped default Qwen3-8B,
   `com.badapple.mlx.plist:32`), merges `prompt.txt`, persona, and workspace
   context, then streams a response.
4. If the model emits a `<tool_call>`, `BadAppleTools` enforces `policy.yaml`
   and asks for approval for destructive tools unless autopilot is enabled.
   Gated actions may be deliberated by the 14-seat council
   (`BadAppleCouncil.swift:274-340`), and every deliberation is ledgered.
5. Filesystem and shell tools run through the `automation_cage`
   (`openat`/`O_NOFOLLOW`).
6. Untrusted tool synthesis runs in `wasm_cage` with bounded fuel, memory, and
   output.
7. Every query, tool call, cache hit, and response is appended to
   `/var/lib/bad_apple/ledger.jsonl` in the format described in
   [docs/LEDGER_FORMAT.md](docs/LEDGER_FORMAT.md).
8. Optional P2P sync can move personas, prompts, and model manifests over the
   encrypted mesh when enabled.

## Authentication and transport

| Layer | Mechanism | Source |
|---|---|---|
| CLI ↔ gatekeeper | SLICKS v1 HMAC-SHA256 / v2 ECDSA P-256 | `bad_apple_ipc.rs:19-26` |
| Gatekeeper ↔ engine | SLICKS proxy; v2 is end-to-end validated | `gatekeeper.rs:540-681` |
| Dashboard | Bearer token + CSRF + loopback Host guard | `badapple-dashboard.rs:187-269`, `:355-372` |
| Mesh | HMAC-SHA256 handshake, AES-256-GCM frames | `AGENTS.md`, `p2p_crypto.rs` |
| Ledger | HMAC-SHA256 (key present) or SHA-256 | `BadAppleSecurity.swift:118-124` |

Limits: `MAX_PROMPT_BYTES = 65,536`, `MAX_NEW_TOKENS = 4,096`,
`MAX_FRAME_BYTES = 1,048,576`, handshake skew 30 s
(`bad_apple_ipc.rs:23-26`).

## State roots

| Root | Contents | Source |
|---|---|---|
| `/var/lib/bad_apple` | ledgers, checkpoints, cache, models, firewall, tape, dashboard token | `BadAppleSecurity.swift:30-33`, dashboard/engine |
| `~/.bad_apple` | strategies, IFY baseline, notes, proposals, persona overrides | `AGENTS.md`, engine |
| `~/.bad_apple_keys` | subject-vault DEKs, outside respawn roots | `AGENTS.md` |

`badapple-respawn` versions both default roots; `badapple tape` and
`badapple-sovereign` also write under `/var/lib/bad_apple`.

## Verified quality gates

```bash
cargo fmt --check
cargo clippy --release --tests
cargo test --release
```

Current inventory: **215** `#[test]` / `#[tokio::test]` attributes and **8**
files in `tests/*.rs`. The Swift menu-bar build is verified with:

```bash
BADAPPLE_NO_SIGN=1 src/platform/apple_desktop/build_bad_apple_menu_bar.sh
```

These commands describe the gates. As of 2026-12-03, `cargo fmt --check` passes
and `cargo build --release` completes after removing the six stale `[[bin]]`
entries and replacing the absolute `coyote` path dependency with a pinned git
dependency. See [SOURCE_OF_TRUTH.md](SOURCE_OF_TRUTH.md) §14.
