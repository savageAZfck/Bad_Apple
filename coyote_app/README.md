# Bad Apple coyote-apple plugin

Bad Apple-specific native extern layer, kept in this repo instead of
`coyote-apple`.

- `plugin.rs` — `COYOTE_PLUGIN_SRC` entry point.
- `mind.rs` — `mind_*` extern bindings (resident substrate over SLICKS).
- `substrate.rs` — SLICKS Unix-socket client.
- `../coyote/mind.cy` — `.cy` declarations for `import "mind"`.
- `mind_probe.cy` — live-substrate probe.

Build:

```sh
./build.sh
```

Set `CYO_PATH` to include `../coyote` so `.cy` programs resolve `import "mind"`.
