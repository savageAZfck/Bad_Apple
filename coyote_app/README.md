# Bad Apple coyote-apple plugin

Bad Apple-specific native extern layer, kept in this repo instead of
`coyote-apple`.

- `plugin.rs` — `COYOTE_PLUGIN_SRC` entry point.
- `mind.rs` — `mind_*` extern bindings (resident substrate over SLICKS).
- `tribrain.rs` — `coyote-apple tribrain` command (Bad Apple tri-brain receipts).
- `substrate.rs` — SLICKS Unix-socket client.
- `../coyote/mind.cy` — `.cy` declarations for `import "mind"`.
- `mind_probe.cy` — live-substrate probe.

Build:

```sh
./build.sh
```

Set `CYO_PATH` to include `../coyote` so `.cy` programs resolve `import "mind"`.

## Proof scripts

`tests/provetribrain_p1_m1_spike.sh`, `tests/provetribrain_p2_m2_switch.sh`,
and `tests/provetribrain_p3_m3_gate.sh` are Bad Apple model artifact proofs.
They use the binary built by `build.sh` at `coyote_app/target/release/coyote-apple`.
