# Rattle, C, C++, Rust, Java, C#, Python, and Coyote (coyote-apple) — 250,000-line aggregation test

> **Superseded:** this test timed `coyote-apple run` cold CLI parsing and does not
> meet the compiled-artifact rule. See `../compiled_gemm/` for the corrected
> benchmark where every execution-table artifact is precompiled and compile time
> is timed separately.

This folder reproduces the aggregation test described in a December 2026 LinkedIn
post about Anthropic's Rattle, and adds Coyote (`coyote-apple`) to the comparison.

## What the program does

- `gen_input.py` writes `input.txt`: 250,000 lines, each `key value`, with
  `key` in `0..1023` and `value` in `0..999`. The input comes from a fixed-seed
  xorshift32 generator (`0x12345678`).
- Every implementation reads all 250,000 lines, sums `value` per `key`, then computes:
  - `M = 1_000_000_007`
  - `total = sum of all sums`
  - for `k = 0..1024`: `checksum = (checksum * 131 + (k * 1_000_003 + sums[k]) % M) % M`
- Every implementation printed exactly the same line:

```text
checksum=971481011 total=124604847 keys=1024 lines=250000
```

## Results

Measured on 2026-12-21 on an Apple M4 Mac (arm64), 16 GiB RAM, macOS 27.2.1.

| Language | Median wall (ms) | Relative to Rust | Peak RSS (MiB) | Peak footprint (MiB) | Build |
| --- | ---: | ---: | ---: | ---: | --- |
| Rust | 10.598 | 1.00x | 1.86 | 1.12 | rustc 1.100.0 `-O` |
| C | 15.702 | 1.48x | 1.66 | 1.09 | Apple clang 21.0.0 `-O3` |
| C++ | 20.043 | 1.89x | 1.67 | 1.09 | Apple clang 21.0.0 `-O3` |
| C# | 33.447 | 3.16x | 51.16 | 31.89 | .NET SDK 10.0.405, Release |
| Java | 78.576 | 7.41x | 71.02 | 51.42 | Temurin 21.0.13.1 |
| Python | 78.621 | 7.42x | 8.77 | 4.88 | Python 3.9.6 |
| Rattle | 174.823 | 16.50x | 4.14 | 3.19 | unproved baseline arm64 build (punnerud/rattle-macos 2026-12-20) |
| Coyote (coyote-apple) | 1740.530 | 164.23x | 27.25 | 21.53 | coyote-apple host VM (`--cpu`) |

Protocol: 7 timed runs per language (median reported) after validation runs. Wall time
includes process startup and reading the input file. Memory is the median of 3 runs
from macOS `/usr/bin/time -l`: "maximum resident set size" and "peak memory footprint",
converted from bytes to MiB. Raw run values are in `results.json`.

## Caveats

- **Rattle is not the official optimized configuration.** Anthropic publishes no
  prebuilt compiler; the official route is an x86-64 Linux bootstrap that takes 4 to 6
  hours on 12 cores with 32 GiB RAM. For this arm64 Mac, the run used the checksum-verified
  community port `punnerud/rattle-macos` release `rattle-native-aarch64-macos-2026-12-20`
  and built `bench.rt` with the documented single-file `--baseline` route (unproved; no
  O3, no Quick, no prover). Its 174.8 ms here is the baseline ARM64 code generator on this
  machine, not Rattle's optimized x86-64 output, so it should not be read as a verdict on
  the performance number in the post. The small peak memory footprint (3.19 MiB) is in the
  same range as the "about 3.3 MiB" in the post.
- **Coyote (coyote-apple) runs on its host VM.** The measurement runs
  `/Users/adamclark/coyote-apple/target/release/coyote-apple run bench.cy --cpu`.
  That includes parsing, typechecking, and interpreting the `.cy` program each time.
  It is not a compiled native implementation, so 164x Rust measures the VM path in
  this test, not a native Coyote backend. Its program uses `read_file`, a `{str: i64}`
  map, `split`, `parse_num`, and `str`.
- **Java, C#, and Python include runtime startup.** All runs include process startup
  and input parsing; no warmup JIT loop is excluded.
- This is one simple workload. It is not a general language verdict.

## Files

- `gen_input.py` — deterministic input generator.
- `bench.py`, `bench.c`, `bench.cpp`, `bench.rs`, `Bench.java`, `Program.cs` +
  `Bench.csproj`, `bench.rt` (Rattle, Rust dialect), `bench.cy` (Coyote).
- `build_rattle_mac.sh` — single-file arm64-macOS Rattle build using the prebuilt
  compiler and standard-library bundle.
- `run_bench.py` — builds, validates output, measures wall time and memory, and writes
  `results.json` and `results_table.md`.
- `results.json`, `results_table.md` — captured results from the run above.

## Reproduce

Toolchains used here were placed under `/tmp/coyote_bench_tools` (JDK 21, .NET SDK 10,
and the Rattle arm64 release). Adjust the paths for your machine.

```sh
cd benchmarks/rattle_250k
python3 gen_input.py

cc -O3 -o bench_c bench.c
c++ -O3 -o bench_cpp bench.cpp
rustc -O -o bench_rs bench.rs

export JAVA_HOME=/tmp/coyote_bench_tools/jdk/Contents/Home
"$JAVA_HOME/bin/javac" Bench.java

export DOTNET_ROOT=/tmp/coyote_bench_tools/dotnet
"$DOTNET_ROOT/dotnet" build -c Release -v q Bench.csproj

export RATTLE=/tmp/coyote_bench_tools/rattle/rattle-aarch64-macos
export RATTLE_LIB=/tmp/coyote_bench_tools/rattle/lib/rattle-lib-aarch64-macos
bash build_rattle_mac.sh bench.rt bench_rattle

export COYOTE=/Users/adamclark/coyote-apple/target/release/coyote-apple
python3 run_bench.py
```
