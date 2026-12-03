# Privacy Policy

Bad Apple is a **cloudless, on-device** runtime. This policy describes what
the current code processes and where it lives. The canonical fact table is
[SOURCE_OF_TRUTH.md](SOURCE_OF_TRUTH.md).

## No cloud dependency

- Inference runs locally. The shipped launchd configuration loads
  `mlx-community/Qwen3-8B-4bit` through MLX
  (`src/platform/apple_bridge/com.badapple.mlx.plist:32`).
- The optional second brain runs Qwen3-4B int8 CoreML shards on the Neural
  Engine. The shipped plist enables it with `BADAPPLE_ANE_BRAIN=1`
  (`com.badapple.mlx.plist:34`).
- Embeddings, RAG, the semantic cache, and the code index are local.
- The shipped plist sets `HF_HUB_OFFLINE=1` (`com.badapple.mlx.plist:88`), so
  the daemon loads cached weights only. Model downloads happen during
  installation or an explicit model operation, not during normal queries.
- The mesh/P2P fabric only contacts peers the user explicitly configures.

## What data stays local

| Data | Location | Notes |
|---|---|---|
| GPU weights | Hugging Face cache (`~/.cache/huggingface`) | Loaded into memory by the engine. |
| ANE shards | `~/.bad_apple/ane/` or the path in `~/.bad_apple/ane_brain` | CoreML artifacts on disk. |
| Audit ledger | `/var/lib/bad_apple/ledger.jsonl` | Hash-chained, redacted before write. |
| Sovereign ledger + checkpoints | `/var/lib/bad_apple/ledger.sovereign.jsonl`, `*.checkpoint.json` | Independent sealed copy. |
| Semantic cache | `/var/lib/bad_apple/semantic_cache.json` | Scoped by persona. |
| Code index | `/var/lib/bad_apple/grounded_index` | redb database. |
| Strategy library | `~/.bad_apple/strategies.redb` | **redb**, not Sled (`strategy_library.rs:4-11`). |
| Personas and prompt | `personas.json`, `prompt.txt` | Hot-reloaded. |
| Subject vault keys | `~/.bad_apple_keys` | Deliberately outside both respawn roots. |
| IFY state | `~/.bad_apple/ify/` | Baseline and findings. |
| Dashboard token | `/var/lib/bad_apple/dashboard.token` | Mode 0600. |

Earlier versions of this file described a 576-D `candle-core` trunk, a
`state.connectome`, and `strategy_db/` Sled persistence. Those components are
not the shipped runtime; the table above reflects the source.

## What may leave the machine

Data can leave only if the user explicitly:

- enables a P2P/mesh peer (`BADAPPLE_P2P=1` or the menu bar toggle),
- enables the MCP server or a custom tool/shortcut that performs network I/O,
- enables the opt-in fleet beacon by setting `beacon_url:` in `policy.yaml`,
- runs a model download (`BADAPPLE_ALLOW_DOWNLOADS=1` or an install-time
  download),
- copies files or logs off the machine manually.

The default posture is local-only. `badapple cert` checks for external
network sockets (`coyote/cert.cy:95-129`).

## Telemetry

There is **no default telemetry**. The dashboard is a loopback-only HTTP
server (`badapple-dashboard.rs:89-92`) and requires a bearer token on every
`/api/*` route (`:362`). Logs are written locally
(`/var/lib/bad_apple/mlx_server.log`, `com.badapple.mlx.plist:89-91`).

The optional fleet beacon is off unless `beacon_url:` is set. When enabled it
emits a signed check-in containing version, architecture, and a SHA-256 of the
IOPlatformUUID — no prompts, no memory contents (`AGENTS.md`).

## Data retention

Ledgers, checkpoints, logs, and state remain until the user deletes them.
`badapple-respawn` snapshots both state roots; `badapple tape` keeps a bounded
ring. Bad Apple does not phone home or perform automatic cleanup.

## Third-party dependencies

Rust and Swift dependencies are compiled in; they are listed in `Cargo.toml`,
`Cargo.lock`, and `src/platform/apple_desktop/MLXInference/Package.swift`.
There is no runtime third-party service for core operation.

## Contact

For privacy or data-handling questions, contact the author via the repository
contact information or `savagetism@icloud.com` (`LICENSE.txt:39`).
