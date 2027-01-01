#!/usr/bin/env python3
"""Run the 250,000-line key-aggregation benchmark across languages.

Measures wall-clock time (median of 7 runs) and macOS memory metrics from
/usr/bin/time -l (median of 3 runs). Writes results.md and results.json.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
TIME_BIN = "/usr/bin/time"
TIMED_RUNS = 7
MEM_RUNS = 3
EXPECTED_OUTPUT = "checksum=971481011 total=124604847 keys=1024 lines=250000"
MIB = 1024 * 1024

JAVA_HOME = Path(os.environ.get("JAVA_HOME", "/tmp/coyote_bench_tools/jdk/Contents/Home"))
DOTNET_ROOT = Path(os.environ.get("DOTNET_ROOT", "/tmp/coyote_bench_tools/dotnet"))
DOTNET = str(DOTNET_ROOT / "dotnet")
RATTLE = os.environ.get("RATTLE")
RATTLE_LIB = os.environ.get("RATTLE_LIB")
COYOTE = os.environ.get("COYOTE") or shutil.which("coyote-apple") or str(
    BASE.parents[2] / "coyote-apple/target/release/coyote-apple"
)


def run(cmd, cwd=BASE, env=None, check=True):
    merged = os.environ.copy()
    if env:
        merged.update(env)
    return subprocess.run(
        cmd, cwd=cwd, env=merged, text=True, capture_output=True, check=check
    )


def compile_all() -> None:
    run(["cc", "-O3", "-o", "bench_c", "bench.c"])
    run(["c++", "-O3", "-o", "bench_cpp", "bench.cpp"])
    run(["rustc", "-O", "-o", "bench_rs", "bench.rs"])
    javac = str(JAVA_HOME / "bin" / "javac")
    run([javac, "Bench.java"])
    dotnet_env = {
        "DOTNET_ROOT": str(DOTNET_ROOT),
        "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
        "DOTNET_NOLOGO": "1",
    }
    run([DOTNET, "build", "-c", "Release", "-v", "q", "Bench.csproj"], env=dotnet_env)
    if not (BASE / "bench_rattle").exists():
        if not RATTLE or not RATTLE_LIB:
            raise SystemExit("bench_rattle missing and RATTLE/RATTLE_LIB are not set")
        env = {"RATTLE": RATTLE, "RATTLE_LIB": RATTLE_LIB}
        run(["bash", "build_rattle_mac.sh", "bench.rt", "bench_rattle"], env=env)


def commands():
    dotnet_env = {
        "DOTNET_ROOT": str(DOTNET_ROOT),
        "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
        "DOTNET_NOLOGO": "1",
    }
    java = str(JAVA_HOME / "bin" / "java")
    return [
        ("Rattle", ["./bench_rattle"], None, "unproved baseline arm64 build (punnerud/rattle-macos 2026-12-20)"),
        ("C", ["./bench_c"], None, "Apple clang 21.0.0 -O3"),
        ("C++", ["./bench_cpp"], None, "Apple clang 21.0.0 -O3"),
        ("Rust", ["./bench_rs"], None, "rustc 1.100.0 -O"),
        ("Java", [java, "-cp", ".", "Bench"], {"JAVA_HOME": str(JAVA_HOME)}, "Temurin 21.0.13.1"),
        ("C#", [DOTNET, "bin/Release/net10.0/Bench.dll"], dotnet_env, ".NET SDK 10.0.405, Release"),
        ("Python", [sys.executable, "bench.py"], None, f"Python {sys.version.split()[0]}"),
        ("Coyote (coyote-apple)", [COYOTE, "run", "bench.cy", "--cpu"], None, "coyote-apple host VM (--cpu)"),
    ]


def clean_coyote_artifacts():
    for name in ("coyote_out", "obj"):
        p = BASE / name
        if p.exists():
            shutil.rmtree(p)


def parse_time_metrics(stderr: str):
    rss = re.search(r"(\d+)\s+maximum resident set size", stderr)
    footprint = re.search(r"(\d+)\s+peak memory footprint", stderr)
    return (int(rss.group(1)) if rss else None,
            int(footprint.group(1)) if footprint else None)


def output_ok(name, stdout):
    lines = [line.strip() for line in stdout.strip().splitlines() if line.strip()]
    if not lines or lines[0] != EXPECTED_OUTPUT:
        return False
    if name.startswith("Coyote"):
        return len(lines) == 1 or (
            len(lines) == 2 and lines[1].startswith("✓ organism returned")
        )
    return len(lines) == 1


def measure(name, cmd, env, note):
    clean_coyote_artifacts()
    for i in range(TIMED_RUNS):
        proc = run(cmd, env=env, check=False)
        if proc.returncode != 0 or not output_ok(name, proc.stdout):
            raise SystemExit(
                f"{name} run {i + 1} failed: rc={proc.returncode} "
                f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
            )
    walls = []
    for _ in range(TIMED_RUNS):
        t0 = time.perf_counter()
        run(cmd, env=env)
        walls.append((time.perf_counter() - t0) * 1000.0)

    rss_vals = []
    footprint_vals = []
    for _ in range(MEM_RUNS):
        proc = run([TIME_BIN, "-l"] + cmd, env=env, check=False)
        if proc.returncode != 0 or not output_ok(name, proc.stdout):
            raise SystemExit(f"{name} memory run failed: {proc.stderr!r}")
        rss, footprint = parse_time_metrics(proc.stderr)
        if rss is None or footprint is None:
            raise SystemExit(f"{name}: could not parse time metrics: {proc.stderr!r}")
        rss_vals.append(rss / MIB)
        footprint_vals.append(footprint / MIB)

    clean_coyote_artifacts()
    return {
        "language": name,
        "note": note,
        "median_wall_ms": round(statistics.median(walls), 3),
        "all_wall_ms": [round(w, 3) for w in walls],
        "median_max_rss_mib": round(statistics.median(rss_vals), 3),
        "median_peak_footprint_mib": round(statistics.median(footprint_vals), 3),
        "output": EXPECTED_OUTPUT,
    }


def main() -> None:
    if not (BASE / "input.txt").exists():
        run([sys.executable, "gen_input.py"])
    compile_all()
    results = [measure(*entry) for entry in commands()]
    best = min(r["median_wall_ms"] for r in results)
    for r in results:
        r["relative_to_fastest"] = round(r["median_wall_ms"] / best, 2)

    (BASE / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    headers = ["Language", "Median wall (ms)", "Relative", "Peak RSS (MiB)", "Peak footprint (MiB)", "Build"]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in results:
        lines.append(
            f"| {r['language']} | {r['median_wall_ms']:.3f} | "
            f"{r['relative_to_fastest']:.2f}x | {r['median_max_rss_mib']:.2f} | "
            f"{r['median_peak_footprint_mib']:.2f} | {r['note']} |"
        )
    table = "\n".join(lines)
    (BASE / "results_table.md").write_text(table + "\n")
    print(table)
    print(f"\nAll runs printed: {EXPECTED_OUTPUT}")


if __name__ == "__main__":
    main()
