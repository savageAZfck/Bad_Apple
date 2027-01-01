# Compiled-artifact matrix benchmark: C, C++, Rust, Java, C#, Python, Rattle, Coyote Metal, Coyote ANE/HWX

A 512×512×512 matrix multiply (`C = A * B^T`) benchmark where **every row in the
execution table uses a prebuilt artifact** and **compile time is recorded
separately**.

- Workload per execution: 134,217,728 multiply-adds.
- Inputs: deterministic xorshift64 seed `123456789`, generated once before the
  timed region; checksum = sum of `C`.
- Machine: Apple M4, 16 GiB, 10 cores, macOS 27.2.1 (arm64).
- Date: 2026-12-21.

## Fail-closed policy

- **Zero Swift / Zero Xcode.** No `.swift` file may exist in the benchmark tree,
  and no script may call the Swift compiler or its Xcode runner. `run_bench.py` rejects
  any such file, source token, or command token before running.
- **Metal GPU row** uses `metal_runner.rs`, a minimal pure-Rust harness compiled
  with `rustc -O`. It calls `Metal.framework` directly through C-ABI
  Objective-C runtime FFI (`objc_msgSend`), linking `-framework Metal
  -framework Foundation -l objc`.
- **ANE row** uses `gemm_ane.cy` → `emit_ane_mil.rs` → `mil_infer` `--target ane
  --emit-hwx` → one reusable `W=64, Cin=512, Cout=512` tile `model.macho`.
  `ane_runner.rs` preallocates 8 input + 8 output wired `_ANEIOSurfaceObject`
  buffers and dispatches all 8 row slices through bare-metal `_ANEModel` /
  `_ANEClient` / `_ANERequest`. Zero CoreML, zero Python.
- **Checksums.** CPU/fp32 rows must stay within absolute 1.0 of `33524772.340`.
  The fp16 ANE row must stay within relative `1e-4`. The ANE output must report
  `target=ANE (HWX)`; a missing marker or CPU/GPU fallback exits non-zero.
- Any policy, checksum, target, or ANE execution failure exits non-zero.

## ANE 512³ tiling

The native emitter's decoded spatial conv1x1 plan fits 64 KiB per lane, so a
single `W=512, Cin=512, Cout=512` task hangs ANE. The benchmark therefore
emits one reusable `W=64, Cin=512, Cout=512` HWX tile and dispatches the 512
spatial/row dimension as 8 slices of 64 rows. The runner reconstructs all 8
slices into the full 512×512 output and checks the fp16 checksum. Each timed
run dispatches all 8 tiles over preallocated wired surfaces; the table reports
the median total wall time and the median sum of the 8 ANE dispatch calls.

## Files

- `gemm.c`, `gemm.cpp`, `gemm.rs`, `Bench.java`, `Program.cs` +
  `Bench.csproj`, `gemm.py`, `gemm.rt` — CPU baselines.
- `gemm.cy` — Coyote Metal source (`a @ b`).
- `gemm_ane.cy` — Coyote 512×512×512 ANE source (`a @ b`).
- `metal_runner.rs` — pure-Rust Metal FFI runner (`rustc -O`).
- `ane_runner.rs` — pure-Rust bare-metal ANE/Espresso FFI runner (`rustc -O`).
- `emit_ane_mil.rs` — strict `.cy` validation + MIL/weights emitter.
- `build_rattle_mac.sh` — single-file arm64 Rattle build.
- `run_bench.py` — compile/execution phases, fail-closed checks, table writer.
- `results.json`, `execution_table.md`, `compile_table.md` — captured results.
- `build/` (git-ignored) — prebuilt artifacts.

## Reproduce

Toolchains used here live under `/tmp/coyote_bench_tools` (JDK 21, .NET SDK 10,
Rattle arm64 release). Adjust `JAVA_HOME`, `DOTNET_ROOT`, `RATTLE`, `RATTLE_LIB`,
`COYOTE`, or `MILC` for your machine.

```sh
cd benchmarks/compiled_gemm
python3 run_bench.py
```
