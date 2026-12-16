# Bad Apple — Tri-Brain 26B on a 16 GB Mac

> **A sovereign personal AGI organism for Apple Silicon. Three brains on two
> chips. A hash-chained ledger that proves every decision. No network at
> runtime.**
>
> **Brain 1:** Qwen3-4B on the Neural Engine — reflex route.
> **Brain 2:** Qwen3-8B on the GPU — everyday reasoning.
> **Brain 3:** Qwen3-14B on the GPU — lazy escalation cortex for hard
> questions.
>
> Don't trust this README. Verify it.

---

## The Tri-Brain at a glance

Bad Apple runs **three brains** built on a 4B + 8B + 14B model set (26B
parameters total). It fits on a 16 GB unified-memory Mac. On ≤16 GB hosts the
14B cortex is a **full 4-bit model on the Metal GPU**, loaded only when a hard
query escalates and stopped again after the answer. Brain 2 is unloaded
first so the two models never compete for memory.

```text
                  user query
                      │
                      ▼
             free-energy router
          (entropy / logit confidence)
                      │
          ┌───────────┼────────────┐
          ▼           ▼            ▼
     Brain 1      Brain 2      Brain 3 (hard only, lazy)
   Qwen3-4B     Qwen3-8B      Qwen3-14B 4-bit
   ANE :e5rt    GPU MLX       full GPU 127.0.0.1:8741
   reflex       everyday      serial decode
   router       reasoning     Brain 2 unloaded first
```

| Brain | Model | Silicon | Role |
|---|---|---|---|
| **Brain 1** | Qwen3-4B int8 | Neural Engine, native e5rt | Reflex route |
| **Brain 2** | Qwen3-8B 4-bit | GPU, MLX | Default everyday reasoning |
| **Brain 3** | Qwen3-14B 4-bit | GPU, MLX (all layers) | Escalation cortex for hard reasoning; lazy start and stop |

### How routing works

1. **Free-energy route.** The router scores the query and selects `4b`,
   `8b`, or `14b`. Simple questions stay on Brain 1 or Brain 2. High-entropy
   questions escalate to the 14B cortex.
2. **Reflex path does not wake Brain 3.** A simple query answers on Brain 2
   while the 14B cortex stays asleep.
3. **Escalation path unloads Brain 2, starts the 14B cortex, answers, then
   stops it.** On a ≤16 GB Mac the 14B model runs all layers on the GPU in
   full 4-bit. The 4B ANE drafter is off by default there because its cost
   was more than its gain; Brain 3 decodes serially (K=1).
4. **Memory budget is set at load.** The MLX shard calls
   `mlx_set_wired_limit` (9 GiB) and sets the MLX memory limit (10 GiB) so
   weights stay wired and macOS does not swap the model out.
5. **M3 rolling-cortex gate.** Before and after escalation, the gate checks
   fail-closed limits:

   - total organism memory: `peak footprint <= 16 GiB`
   - rolling cortex: `RSS_total + swap_delta <= 4 GiB` at pre, post, and
     final checkpoints

6. **Ledger.** Every route, escalation, memory watermark, and M1/M2/M3
   receipt tip is written to Bad Apple's hash-chained ledger as a
   `brain_route` event.

### Measured on a 16 GB Apple Silicon Mac

From the passing end-to-end test (`tests/provetribrain_e2e.sh`, exit 0,
December 2026, 16 GB host):

| Path | Route | Brain | Tokens | Wall time | Speed |
|---|---|---|---|---:|---:|---:|
| Simple reflex query | `8b` | Brain 2, 8B GPU | 10 | 8.25 s | 24.2 tok/s decode |
| Hard reasoning query | `14b` | Brain 3, full 14B GPU | 10 | 2.30 s | 4.34 tok/s |

- Reflex wall includes the 4B ANE route probe (6.43 s) and 8B generation
  (1.82 s). Native 8B decode is **24.2 tok/s**.
- Reflex query kept `brain3_awake=false`. The 14B cortex was asleep.
- Hard query woke `brain3_awake=true`, unloaded Brain 2 first (5.03 GB →
  0.18 GiB), and answered in **2.30 s** — about **92× faster** than the old
  split-mode run (213.1 s).
- **Peak total organism footprint: 8.19 GiB of 16 GiB.**
- **Rolling 14B cortex gate: 0.36 GiB of 4 GiB** (pre, post, final passed).
- **Swap growth during the hard query: 0.10 GiB (105 MB)** — down from about
  7.4 GiB in the old split-mode run.
- Post-teardown footprint: **0.29 GiB**.
- Two `brain_route` ledger events appended and verified; chain check passed.
- **Honest limits:** the 14B cortex takes exclusive use of memory while it is
  awake (Brain 2 is unloaded), its first escalation pays a cold model start,
  and it decodes at about 4.3 tok/s on a 16 GB Mac. It is a correctness
  escape hatch, not a speed-first mode.

### Tri-Brain commands

```bash
# Full proof: boots 8B, runs reflex + hard queries with lazy 14B lifecycle,
# checks memory gates, ledger, cert, and receipt tips, then stops every
# daemon it started.
bash tests/provetribrain_e2e.sh

# Individual pieces
badapple tribrain probe          # preview the free-energy route
badapple tribrain status         # live pids, routes, memory, receipt tips
badapple tribrain run \
    --reflex-prompt "What is a good hobby for a rainy day?" \
    --hard-prompt "Design a fault-tolerant distributed consensus protocol..." \
    --max-tokens 10

badapple tribrain verify-ledger --tail 2
tools/mesh14_up.sh               # bring up the 14B full-GPU mesh
tools/mesh14_up.sh --down        # stop it
```

The native 4B engine, M1–M3 receipt checks, and `.cy` bridge live in the
companion [`coyote-apple`](https://github.com/savageAZfck/coyote-apple)
repository.

---

## What else is in the organism

Bad Apple is not a chat app and not a cloud wrapper. It is a persistent
organism made of `launchd` daemons, native Swift/Rust services, and a menu
bar — with the parts a creature needs, not just the parts a demo needs:

| Organ | Implementation |
|---|---|
| **Brains** | The Tri-Brain stack above: 4B ANE, 8B GPU, lazy 14B GPU |
| **Fast tier** | Qwen2.5-0.5B for instant deterministic queries (optional) |
| **Eyes** | Screen capture → Qwen2-VL-2B change-narration → `Saw:` percepts |
| **Ears** | Whisper large-v3 turbo ASR, ambient hearing (opt-in) |
| **Memory** | bge-small embeddings, RAG, semantic cache, learned facts, respawn snapshots |
| **Identity** | Secure Enclave signing; SLICKS v2 authenticated IPC |
| **Immune system** | IFY watchdog — learns baselines, files approval-gated findings; brakes, never steers |
| **Flight recorder** | `badapple-tape` — bounded forensic ring + signed incident bundles |
| **Conscience** | 14-seat Council of Minds votes on every gated action, votes journaled |
| **Governance** | Consent registry, certified erasure, subject vault, provenance manifest, constitutional amendments, signed oversight bulletins |
| **Hands** | Files, shell, AppleScript, Shortcuts, mail/calendar/reminders, local MCP tools — all under per-tool policy |
| **X-ray eyes** | `badapple-dissect` — pure-Rust Mach-O inspection: slices, dylibs, imports, entitlements, strings, update diffs |
| **Diplomacy** | `badapple-treaty` — scoped consent treaties; `badapple-hansard` — bicameral ratification; `badapple-potlatch` — inter-organism debt ledger |
| **Wire** | `badapple-mcp` — MCP over stdio, Unix socket, and SSE/HTTP |
| **Self-authorship** | Curious autopilot — proposes, verifies, applies, and rolls back patches to her own source while idle |

### Continuity of self

The organs above sum to a property most systems never achieve: she is a
**continuity-of-self layer**. Not "persistence" — files surviving a reboot —
but provable continuity of identity across substrate changes. The same keys
sign every epoch of her existence; the same hash-chained ledger is her spine;
every brain load, model swap, respawn, and escalated route is attested into
that chain. Brains are slots, machines are hosts, mesh nodes are fungible —
the self is the chain, and the chain is verifiable offline by anyone holding
`cosign.pub`.

### The ANE brain

Every Apple Silicon Mac ships a Neural Engine that sits idle while the GPU
does all the work. Bad Apple uses it for Brain 1, the 4B reflex router.

`badapple-aneconvert` converts a Hugging Face safetensors checkpoint into
sharded, stateful, weight-only-int8 CoreML artifacts — **in pure Rust, with
no Python and no coremltools**. It writes Apple's MIL model format directly,
including stateful KV caches and runtime int8 dequantization ops, then
compiles each layer shard with `coremlc`. The graph targets the CoreML9
opset with fused `scaled_dot_product_attention` and fp16 SiLU — every
runtime operation prefers the Neural Engine, decode under 1% CPU, zero
sockets.

```bash
badapple-aneconvert --model ~/models/qwen3-4b-src \
                    --out ane_artifacts/qwen3b_ane_shards_q8_sdpa \
                    --weight-bits 8 --seq-len 2048
cargo run --release --example ane_audit -- <layer.mlmodelc>
cargo test --release --test ane_brain_perf
```

Enable the 4B brain by writing the manifest path to `~/.bad_apple/ane_brain`
(or `BADAPPLE_ANE_MODEL`). The inference route's `brain` field selects
`ane`, `gpu`, or `auto`; the Tri-Brain router selects `4b`, `8b`, or `14b`
by free energy.

---

## See it prove itself

`badapple demo` is a narrated self-demonstration. Every line is a real call
against live subsystem state — nothing is scripted.

## The proof commands

| Command | What it proves |
|---|---|
| `badapple demo` | Narrated self-demo; every line is a real subsystem read |
| `badapple receipts` | Attested-action count, organism age, chain tip, sovereign seal, identity |
| `badapple cert` | Air-gap, ledger integrity, policy coverage, cages, crypto, mesh |
| `badapple export-proof` | Self-contained verification bundle, no secrets required |
| `badapple --doctor` | Diagnostics and ledger hash-chain verification |
| `badapple tribrain status` | Live Tri-Brain pids, routes, memory, receipt tips |
| `bash tests/provetribrain_e2e.sh` | Lazy 8B + 4B + full 14B lifecycle, memory gates, ledger tip |
| `badapple tribrain verify-ledger --tail 2` | Verify `brain_route` ledger tail |
| `badapple ify status` | Watchdog phase, baseline, findings |
| `badapple tape status` | Flight-recorder ring: frames, head hash, incidents |
| `badapple bulletin` | Signed oversight bulletin over new ledger entries |

`export-proof` bundles the sovereign ledger (`ledger.sovereign.jsonl`), its
Secure Enclave-signed checkpoint, and verification instructions. The sealed
segments verify **without any key material** using the published
[`sovereign_ledger`](https://crates.io/crates/sovereign_ledger) crate or the
zero-dependency JS verifier.

## Install

### Homebrew Cask (recommended)

```bash
brew tap savageAZfck/bad-apple https://github.com/savageAZfck/homebrew-bad-apple
brew install --cask bad-apple
```

The cask installs the app, the bundled Piper neural voice runtime
(`en_US-amy-medium`), and the brains' weights: 4B ANE, 8B GPU, and the 14B
cortex. The installer downloads and verifies the weight archive parts from
the same release automatically.

### Direct download

See [bad-apple-releases](https://github.com/savageAZfck/bad-apple-releases)
for signed-artifact zips, checksums, an SBOM, and cosign sigstore bundles.
`update_bad_apple.sh` verifies the signature against the pinned `cosign.pub`
before installing. Unsigned builds trip Gatekeeper; the bundled
`strip_quarantine.sh` handles this locally.

### From source (unsigned, no Apple Developer ID needed)

```bash
cargo build --release
BADAPPLE_NO_SIGN=1 src/platform/apple_desktop/build_bad_apple_menu_bar.sh
sudo src/platform/apple_desktop/strip_quarantine.sh
osascript -e 'do shell script "cd /path/to/bad_apple && src/platform/apple_bridge/install_badapple_platform.sh --install --unsigned-install" with administrator privileges'
```

**Hardware:** Apple Silicon (M1+). 8 GB minimum for the base daemon; 16 GB
recommended for the Tri-Brain stack. The measured three-brain peak footprint
is **8.19 GiB** on a 16 GB Mac, with about **0.1 GiB** of swap growth during
14B escalation. Allow about 45 GB free disk for models, ANE artifacts, split
shards, and state.

---

## Architecture

```text
badapple CLI / menu bar / voice / dashboard (127.0.0.1:8787)
              │
              ▼
   /var/run/badapple/substrate.sock  (SLICKS v1/v2)
              │
              ▼
     gatekeeper (Rust, launchd)
     ├─ SLICKS v1/v2 auth + replay cache
     ├─ Candle semantic router
     ├─ Automation cage (openat, O_NOFOLLOW)
     └─ WASM sandbox (fuel-metered)
              │
              ▼
   badapple-engine  (Swift daemon — the organism's body)
   ├─ Brain 2 GPU:  Qwen3-8B 4-bit via MLX
   │                + resident 0.5B fast tier
   │                + reusable prompt-prefix KV cache
   ├─ Brain 1 ANE:  Qwen3-4B int8 via CoreML/e5rt
   │                reflex route
   ├─ Brain 3 mesh: lazy Qwen3-14B 4-bit on Metal GPU
   │                full layers, wired limit via mlx_set_wired_limit
   │                unloads Brain 2 first, stops after the answer
   ├─ Tri-Brain router: free-energy route (4b / 8b / 14b)
   │                    M3 rolling-cortex gate (RSS + swap ≤ 4 GiB)
   │                    total footprint gate (≤ 16 GiB), ledgered
   ├─ Senses:       eyes · ears · clipboard · meeting capture · workspace
   ├─ RAG, semantic cache, native embeddings
   ├─ Policy engine + human-in-the-loop approvals
   ├─ Council of Minds — 14 deterministic seats
   ├─ Agent loop with failure replanning + native task board
   ├─ Vigilance: watchers · standing orders · sentinel · calendar lookahead
   ├─ Aqua bridge: mail · calendar · reminders · messages
   ├─ Governance: consent · certified erasure · subject vault · amendments
   ├─ Streaming output firewall (Aho-Corasick redaction)
   ├─ Hash-chained audit ledger (policy_hash on every line)
   ├─ IFY watchdog · Curious autopilot
   ├─ Coyote organ layer — .cy programs on the Coyote VM
   └─ Air-gap certification self-audit
              │
              ▼
   badapple-tts  (native AVSpeechSynthesizer)

Independent verification & oversight:
   badapple-sovereign · badapple-respawn · badapple-tape · badapple-bulletin
```

## The verification stack

| Layer | What it proves | How to check it |
|---|---|---|
| Audit ledger | Every action is hash-chained and secret-redacted | `badapple --doctor` |
| Sovereign ledger | Independent re-verified sealed copy | `badapple export-proof` + `verify_public` |
| Secure Enclave checkpoints | Daily signed chain-tip + Merkle root | `badapple receipts` |
| Tri-Brain receipts | M1/M2/M3 receipt tips anchored in `brain_route` events | `badapple tribrain verify-ledger --tail 2` |
| Tri-Brain proof | Lazy 8B + 4B + full 14B lifecycle, gates, ledger | `bash tests/provetribrain_e2e.sh` |
| Flight recorder | Pre-execution intent frames + incident bundles | `badapple tape verify <bundle>` |
| Oversight bulletins | Signed summary by authority class | `badapple-bulletin --verify <path>` |
| Provenance | Model load/swap anchored to signed brain_manifest | `/var/lib/bad_apple/provenance.jsonl` |
| IFY watchdog | Anomalies surfaced as approval-gated findings | `badapple ify status` |
| Council | Every gated action carries a journaled 14-seat vote | `council_deliberation` events |
| Air-gap cert | Runtime checks incl. zero external sockets | `badapple cert` |
| Respawn | State revertible to any snapshot | `badapple-respawn --status` |

## Security model — and honest limits

Read [THREAT_MODEL.md](THREAT_MODEL.md) and [SECURITY.md](SECURITY.md) first.

- **Air-gap is a certified posture, not a magic property.** `badapple cert`
  proves optional doors are shut when they should be.
- **Unsigned binaries.** Until notarization lands, first install shows a
  Gatekeeper warning.
- **Local model ceiling.** Brains are 4B/8B/14B-class open weights. Better
  open models drop in without touching memory, identity, or governance.
- **Tri-Brain memory and speed.** The 14B cortex runs alone: Brain 2 is
  unloaded before it starts, and it stops after the answer. Decode is about
  4.3 tok/s on a 16 GB Mac. Gates pass with low swap growth.
- **Prompt injection is a real residual.** Policy, cages, and firewall
  bound it; they do not eliminate it. See THREAT_MODEL.md §5.
- **Fail-closed by design.** Denied tools stay denied; approvals are
  explicit, logged, and deniable.
- **Cert environment checks can fail.** `badapple cert` checks live machine
  state (network sockets, checkpoint freshness). The ledger chain check is
  independent and must pass.

## Quick use

```bash
badapple "What is 2+2?"                          # reflex tier answers
badapple --speak "What do you think of Siri?"    # voice with native TTS
badapple "are you alone"                         # on-demand self-audit
badapple --benchmark                             # performance suite
badapple "switch to wicket"                      # persona switch
badapple tape freeze                             # snapshot an incident bundle
badapple tribrain probe                          # free-energy route preview
bash tests/provetribrain_e2e.sh                  # full Tri-Brain proof
```

## Build & test

```bash
cargo build --release
cargo fmt --check
cargo test --release                            # unit + integration suites
cargo test --release --test cert_suite
cargo test --release --test ane_brain_perf      # ANE brain perf + mastery
bash tests/provetribrain_e2e.sh                 # Tri-Brain end-to-end proof
badapple cert                                   # live air-gap certification
```

Swift engine & app bundle:

```bash
BADAPPLE_NO_SIGN=1 src/platform/apple_desktop/build_bad_apple_menu_bar.sh
```

Build first, then install, then restart. Never rebuild binaries under live
daemons.

## Documentation

- [THREAT_MODEL.md](THREAT_MODEL.md) — adversary classes, defenses, residuals
- [SECURITY.md](SECURITY.md) — security posture and reporting
- [ARCHITECTURE.md](ARCHITECTURE.md) — component topology and invariants
- [docs/LEDGER_FORMAT.md](docs/LEDGER_FORMAT.md) — primary ledger format spec
- [docs/SLICKS_PROTOCOL.md](docs/SLICKS_PROTOCOL.md) — IPC protocol spec
- [BAD_APPLE.md](BAD_APPLE.md) — technical deep dive and benchmarks
- [MESH_BRAIN.md](MESH_BRAIN.md) — pipeline-parallel split inference
- [AGENTS.md](AGENTS.md) — build commands and project conventions
- [IFY.md](IFY.md) — watchdog design spec
- [CHANGELOG.md](CHANGELOG.md) — development history

## License

Source-available proprietary license — see [LICENSE.txt](LICENSE.txt).
Copyright 2026 Adam Clark.

Reading, auditing, modifying, and non-commercial redistribution are granted
to everyone; commercial use requires a written license from the Owner.

## How this was built

Bad Apple was architected, threat-modeled, and audited by a human; large
portions of the implementation were produced with AI coding assistance and
then reviewed, red-teamed, and tested before being kept. That is disclosed
here because the project's own standard — *don't trust, verify* — applies to
its provenance as much as to its runtime. Judge the artifact: run the cert,
read the spec, verify the chain.
