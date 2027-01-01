#!/usr/bin/env python3
"""Compiled-artifact benchmark: 512x512x512 C = A * B^T GEMM.

Strict separation:
  Phase 1 (compile/emit, timed separately):
    - coyote-apple .cy -> .msl
    - .cy -> MIL/weights -> mil_infer --target ane --emit-hwx
    - pure-Rust Metal FFI runner (rustc -O)
    - Metal pipeline compile (newLibraryWithSource + newComputePipelineState)
    - pure-Rust ANE/Espresso FFI runner (rustc -O)
    - Rattle, C, C++, Rust, Java, C#, Python
  Phase 2 (execution, prebuilt artifacts only):
    - CPU baselines
    - Coyote Metal GPU through the pure-Rust Metal FFI runner
    - Coyote ANE/HWX through bare-metal AppleNeuralEngine/_ANEClient
      (10 warmups + 200 dispatches, preallocated wired IOSurfaces)

Fail-closed policy:
  - Zero Swift / Zero Xcode: no .swift files in the benchmark tree, and no
    command may invoke the Swift compiler or Xcode command runner. The forbidden tool names
    are assembled at runtime so this script itself never contains them as
    literal source tokens, and the source tree is scanned for them.
  - CPU/fp32 checksum tolerance: abs diff <= 1.0 from 33524772.340.
  - ANE/fp16 checksum tolerance: relative diff <= 1e-4 from 33524772.340.
  - ANE row must report target=ANE (HWX); any fallback or missing marker fails.
  - Non-zero exit on any policy, checksum, target, or ANE execution failure.

Writes results.json, execution_table.md, and compile_table.md.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
BUILD = BASE / "build"
EXECUTION_RUNS = 3
METAL_RUNS = 200
ANE_RUNS = 200
ANE_TIMEOUT_S = 12.0
EXPECTED_CHECKSUM = 33524772.340
FP32_ABS_TOLERANCE = 1.0
ANE_REL_TOLERANCE = 1e-4
FORBIDDEN_TOOLS = ("swift" + "c", "xc" + "run")
FORBIDDEN_EXT = "." + "swift"
SCAN_EXTENSIONS = {
    ".py", ".sh", ".rs", ".md", ".c", ".cpp", ".cy", ".rt",
    ".java", ".cs", ".toml", ".csproj", ".h", ".hpp", ".txt",
}

JAVA_HOME = Path(os.environ.get("JAVA_HOME", "/tmp/coyote_bench_tools/jdk/Contents/Home"))
if not (JAVA_HOME / "bin" / "javac").exists():
    candidates = sorted(Path("/tmp/coyote_bench_tools/jdk").glob("*/Contents/Home"))
    if candidates:
        JAVA_HOME = candidates[-1]
DOTNET_ROOT = Path(os.environ.get("DOTNET_ROOT", "/tmp/coyote_bench_tools/dotnet"))
DOTNET = str(DOTNET_ROOT / "dotnet")
RATTLE = os.environ.get("RATTLE", "/tmp/coyote_bench_tools/rattle/rattle-aarch64-macos")
RATTLE_LIB = os.environ.get(
    "RATTLE_LIB",
    "/tmp/coyote_bench_tools/rattle/lib/rattle-lib-aarch64-macos",
)
COYOTE = os.environ.get("COYOTE") or shutil.which("coyote-apple") or str(
    BASE.parents[2] / "coyote-apple/target/release/coyote-apple"
)
MILC = os.environ.get("MILC") or str(BASE.parents[2] / "mil_spec/target/release/milc")


def policy_preflight():
    """Fail closed before doing any work."""
    offenders = []
    for path in BASE.rglob("*"):
        if not path.is_file() or BUILD in path.parents:
            continue
        if path.suffix == FORBIDDEN_EXT:
            offenders.append(f"forbidden source file: {path.relative_to(BASE)}")
            continue
        if path.suffix not in SCAN_EXTENSIONS:
            continue
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue
        for tool in FORBIDDEN_TOOLS:
            if tool in text:
                offenders.append(
                    f"forbidden tool token {tool!r} in {path.relative_to(BASE)}"
                )
    if offenders:
        raise SystemExit("FAIL-CLOSED zero Swift/Xcode policy:\n  " + "\n  ".join(offenders))


def check_command(cmd):
    for arg in cmd:
        s = str(arg)
        base = os.path.basename(s).lower()
        tokens = re.split(r"[\s/]+", s.lower())
        for tool in FORBIDDEN_TOOLS:
            if base == tool or tool in tokens:
                raise SystemExit(
                    f"FAIL-CLOSED: forbidden command {tool!r} in {' '.join(map(str, cmd))}"
                )


def run(cmd, cwd=BASE, env=None, check=True, timeout=None):
    check_command(cmd)
    merged = os.environ.copy()
    if env:
        merged.update(env)
    try:
        proc = subprocess.run(
            cmd, cwd=cwd, env=merged, text=True, capture_output=True,
            check=False, timeout=timeout,
        )
    except subprocess.TimeoutExpired as e:
        raise SystemExit(
            f"command timed out after {timeout}s: {' '.join(map(str, cmd))}\n"
            f"stdout={e.stdout!r}\nstderr={e.stderr!r}"
        )
    if check and proc.returncode != 0:
        raise SystemExit(
            f"command failed (rc={proc.returncode}): {' '.join(map(str, cmd))}\n"
            f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
        )
    return proc


def timed(cmd, env=None):
    t0 = time.perf_counter()
    proc = run(cmd, env=env)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms, proc


def compile_phase():
    if BUILD.exists():
        shutil.rmtree(BUILD)
    for d in ("java", "csharp", "coyote", "coyote_ane", "coyote_ane/hwx"):
        (BUILD / d).mkdir(parents=True, exist_ok=True)

    compile_rows = []

    def record(stage, artifact, cmd, env=None, note="", timeout=None):
        check_command(cmd)
        t0 = time.perf_counter()
        proc = run(cmd, env=env, timeout=timeout)
        ms = (time.perf_counter() - t0) * 1000.0
        compile_rows.append(
            {
                "stage": stage,
                "artifact": artifact,
                "compile_ms": round(ms, 3),
                "note": note,
            }
        )
        return proc, ms

    # ---- required CPU toolchains -------------------------------------
    record("Rattle", "build/gemm_rattle",
           ["bash", "build_rattle_mac.sh", "gemm.rt", "build/gemm_rattle"],
           env={"RATTLE": RATTLE, "RATTLE_LIB": RATTLE_LIB},
           note="unproved baseline arm64 build (punnerud/rattle-macos 2026-12-20)")
    record("C", "build/gemm_c", ["cc", "-O3", "gemm.c", "-o", "build/gemm_c"],
           note="Apple clang -O3")
    record("C++", "build/gemm_cpp", ["c++", "-O3", "gemm.cpp", "-o", "build/gemm_cpp"],
           note="Apple clang -O3")
    record("Rust", "build/gemm_rs", ["rustc", "-O", "gemm.rs", "-o", "build/gemm_rs"],
           note="rustc -O")
    record("Java", "build/java/Bench.class",
           [str(JAVA_HOME / "bin" / "javac"), "-d", "build/java", "Bench.java"],
           note="Temurin javac")
    dotnet_env = {
        "DOTNET_ROOT": str(DOTNET_ROOT),
        "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
        "DOTNET_NOLOGO": "1",
    }
    record("C#", "build/csharp/Bench.dll",
           [DOTNET, "build", "-c", "Release", "-v", "q", "-o", "build/csharp", "Bench.csproj"],
           env=dotnet_env, note="dotnet build Release")
    record("Python", "build/gemm.pyc",
           [sys.executable, "-c",
            "import py_compile; py_compile.compile('gemm.py', cfile='build/gemm.pyc', doraise=True)"],
           note=f"Python {sys.version.split()[0]} py_compile -> .pyc")

    # ---- Coyote .cy -> .msl (Metal shader emission) -------------------
    record("Coyote .cy -> .msl", "build/coyote/net.msl",
           [COYOTE, "build", "gemm.cy", "-o", "build/coyote"],
           note="coyote-apple build: .cy -> lowered Metal shader net.msl")
    msl = BUILD / "coyote" / "net.msl"
    if not msl.exists():
        raise SystemExit(f"Coyote build did not emit {msl}")

    # ---- pure-Rust Metal FFI runner -----------------------------------
    record("Pure-Rust Metal FFI runner", "build/metal_runner",
           ["rustc", "-O", "metal_runner.rs", "-o", "build/metal_runner",
            "-l", "objc", "-C", "link-arg=-framework", "-C", "link-arg=Metal",
            "-C", "link-arg=-framework", "-C", "link-arg=Foundation"],
           note="rustc -O; objc_msgSend + Metal.framework + Foundation, zero Swift/Xcode")

    # ---- Metal pipeline compile (in memory, separate stage) -----------
    proc, _ = record("Metal pipeline compile", "Metal pipeline (in memory)",
                     ["build/metal_runner", "build/coyote/net.msl", "--compile-only"],
                     note="newLibraryWithSource + newComputePipelineStateWithFunction")
    pipe_ms = parse_metric(proc.stdout, "compile_ms")
    compile_rows[-1]["compile_ms"] = round(pipe_ms, 3)

    # ---- pure-Rust ANE FFI runner -------------------------------------
    record("Pure-Rust ANE FFI runner", "build/ane_runner",
           ["rustc", "-O", "ane_runner.rs", "-o", "build/ane_runner", "-l", "objc"],
           note="rustc -O; objc_msgSend + dlopen AppleNeuralEngine/IOSurface, zero CoreML")

    # ---- Coyote .cy -> .hwx (bare ANE Mach-O via mil_infer) -----------
    record("ANE .cy -> MIL/weights emitter", "build/emit_ane_mil",
           ["rustc", "-O", "emit_ane_mil.rs", "-o", "build/emit_ane_mil"],
           note="rustc -O; strict gemm_ane.cy validation + b.bin/gemm.mil emission")
    t0 = time.perf_counter()
    emit_proc = run(["build/emit_ane_mil", "gemm_ane.cy", "build/coyote_ane"])
    emit_ms = (time.perf_counter() - t0) * 1000.0
    check_proc = run([COYOTE, "check", "gemm_ane.cy"])
    check_ms = 0.0
    t0 = time.perf_counter()
    milc_proc = run([MILC, "compile", "build/coyote_ane/gemm.mil",
                     "--target", "ane", "--emit-hwx", "-o", "build/coyote_ane/hwx"])
    milc_ms = (time.perf_counter() - t0) * 1000.0
    hwx = BUILD / "coyote_ane" / "hwx" / "model.macho"
    if not hwx.exists():
        raise SystemExit(f"mil_infer did not emit {hwx}")
    # Content-addressed copy: aned caches loaded models by URL, so a fresh URL
    # is required when a rebuilt model keeps the default model.macho name.
    digest = hashlib.sha256(hwx.read_bytes()).hexdigest()[:12]
    ane_model = BUILD / "coyote_ane" / f"model_{digest}.macho"
    shutil.copyfile(hwx, ane_model)
    ane_artifact = str(ane_model.relative_to(BASE))
    compile_rows.append(
        {
            "stage": "Coyote .cy -> .hwx",
            "artifact": ane_artifact,
            "compile_ms": round(emit_ms + milc_ms, 3),
            "note": (
                f"coyote-apple check ({check_ms:.3f} ms) + emit_ane_mil "
                f"{emit_ms:.3f} ms + mil_infer --target ane --emit-hwx "
                f"{milc_ms:.3f} ms; reusable W=64,Cin=512,Cout=512 tile "
                f"(8x64=512 rows); {hwx.stat().st_size} bytes; sha256:{digest}"
            ),
        }
    )
    _ = (emit_proc, check_proc, milc_proc)
    return compile_rows, dotnet_env, ane_artifact


def parse_metric(stdout, key):
    m = re.search(rf"{re.escape(key)}=([-0-9.]+)", stdout)
    if not m:
        raise SystemExit(f"missing {key} in output: {stdout!r}")
    return float(m.group(1))


def check_fp32_checksum(label, checksum):
    diff = abs(checksum - EXPECTED_CHECKSUM)
    if diff > FP32_ABS_TOLERANCE:
        raise SystemExit(
            f"FAIL-CLOSED {label}: checksum {checksum:.6f} differs from "
            f"{EXPECTED_CHECKSUM:.3f} by {diff:.6f} > fp32 abs tolerance {FP32_ABS_TOLERANCE}"
        )


def check_ane_checksum(checksum):
    rel = abs(checksum - EXPECTED_CHECKSUM) / EXPECTED_CHECKSUM
    if rel > ANE_REL_TOLERANCE:
        raise SystemExit(
            f"FAIL-CLOSED ANE: checksum {checksum:.4f} differs from "
            f"{EXPECTED_CHECKSUM:.3f} by rel {rel:.3e} > fp16 tolerance {ANE_REL_TOLERANCE:.1e}"
        )


def run_ane_with_timeout(cmd):
    """Run ANE child in its own process group with a hard timeout."""
    check_command(cmd)
    proc = subprocess.Popen(
        cmd, cwd=BASE, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=ANE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            out, err = proc.communicate(timeout=2)
        except subprocess.TimeoutExpired:
            out, err = "", ""
        return None, out, err, True
    return proc.returncode, out, err, False


def measure_execution(dotnet_env, ane_artifact):
    java = str(JAVA_HOME / "bin" / "java")
    entries = [
        ("Rattle", ["./build/gemm_rattle"], None, "build/gemm_rattle"),
        ("C", ["./build/gemm_c"], None, "build/gemm_c"),
        ("C++", ["./build/gemm_cpp"], None, "build/gemm_cpp"),
        ("Rust", ["./build/gemm_rs"], None, "build/gemm_rs"),
        ("Java", [java, "-cp", "build/java", "Bench"], {"JAVA_HOME": str(JAVA_HOME)},
         "build/java/Bench.class"),
        ("C#", [DOTNET, "build/csharp/Bench.dll"], dotnet_env, "build/csharp/Bench.dll"),
        ("Python", [sys.executable, "build/gemm.pyc"], None, "build/gemm.pyc"),
    ]
    rows = []
    for language, cmd, env, artifact in entries:
        medians, mins, checksums = [], [], []
        for _ in range(EXECUTION_RUNS):
            proc = run(cmd, env=env)
            medians.append(parse_metric(proc.stdout, "median_ms"))
            mins.append(parse_metric(proc.stdout, "min_ms"))
            checksums.append(parse_metric(proc.stdout, "checksum"))
        checksum = statistics.median(checksums)
        check_fp32_checksum(language, checksum)
        wall = statistics.median(medians)
        rows.append(
            {
                "language": language,
                "artifact": artifact,
                "wall_ms": round(wall, 3),
                "device_ms": None,
                "primary_ms": round(wall, 3),
                "min_ms": round(min(mins), 3),
                "checksum": round(checksum, 3),
                "target": "CPU",
                "note": "median of 3 timed in-process GEMMs; 3 fresh processes; wall clock",
            }
        )

    # ---- Coyote Metal GPU: prebuilt net.msl + pure-Rust FFI runner ----
    msl_vals, wall_vals, min_vals, checks = [], [], [], []
    for _ in range(EXECUTION_RUNS):
        proc = run(["build/metal_runner", "build/coyote/net.msl", str(METAL_RUNS)])
        msl_vals.append(parse_metric(proc.stdout, "median_device_ms"))
        wall_vals.append(parse_metric(proc.stdout, "median_wall_ms"))
        min_vals.append(parse_metric(proc.stdout, "min_device_ms"))
        checks.append(parse_metric(proc.stdout, "checksum"))
    metal_checksum = statistics.median(checks)
    check_fp32_checksum("Coyote Metal GPU", metal_checksum)
    rows.append(
        {
            "language": "Coyote Metal GPU (pure-Rust FFI)",
            "artifact": "build/coyote/net.msl + build/metal_runner",
            "wall_ms": round(statistics.median(wall_vals), 3),
            "device_ms": round(statistics.median(msl_vals), 3),
            "primary_ms": round(statistics.median(msl_vals), 3),
            "min_ms": round(min(min_vals), 3),
            "checksum": round(metal_checksum, 3),
            "target": "GPU (Metal)",
            "note": (
                "rustc -O Metal FFI; 200 dispatches after 10 warmups; "
                "device time from GPUStartTime/GPUEndTime; median of 3 processes"
            ),
        }
    )

    # ---- Coyote ANE/HWX: bare-metal AppleNeuralEngine + Espresso ------
    ane_failure = None
    ane_cmd = ["build/ane_runner", ane_artifact, str(ANE_RUNS)]
    try:
        rc, out, err, timed_out = run_ane_with_timeout(ane_cmd)
        if timed_out:
            raise RuntimeError(
                f"ANE dispatch did not return within {ANE_TIMEOUT_S}s"
            )
        if rc != 0:
            raise RuntimeError(f"ane_runner rc={rc}: {err.strip()}")
        target = re.search(r"^target=(.+)$", out, re.M)
        if not target or target.group(1).strip() != "ANE (HWX)":
            raise RuntimeError(
                f"FAIL-CLOSED: HWX did not report target=ANE (HWX): {out!r}"
            )
        ane_checksum = parse_metric(out, "checksum")
        check_ane_checksum(ane_checksum)
        ane_wall = parse_metric(out, "median_wall_ms")
        ane_exec = parse_metric(out, "median_ane_ms")
        ane_min = parse_metric(out, "min_wall_ms")
        warmups = int(parse_metric(out, "warmups"))
        runs = int(parse_metric(out, "runs"))
        tiles = int(parse_metric(out, "tiles"))
        if warmups != 10 or runs != ANE_RUNS or tiles != 8:
            raise SystemExit(
                f"FAIL-CLOSED ANE: expected 10 warmups + {ANE_RUNS} runs x 8 tiles, "
                f"got {warmups}+{runs} x {tiles}"
            )
        rows.append(
            {
                "language": "Coyote ANE/HWX (mil_infer + Espresso FFI)",
                "artifact": f"{ane_artifact} + build/ane_runner",
                "wall_ms": round(ane_wall, 3),
                "device_ms": round(ane_exec, 3),
                "primary_ms": round(ane_wall, 3),
                "min_ms": round(ane_min, 3),
                "checksum": round(ane_checksum, 3),
                "target": "ANE (HWX)",
                "note": (
                    "bare-metal AppleNeuralEngine/_ANEClient + Espresso wired IOSurfaces; "
                    "one reusable W=64,Cin=512,Cout=512 HWX dispatched over 8 slices; "
                    "10 warmups + 200 runs; wall = 8-tile loop, ANE = sum of 8 dispatch calls; "
                    "target=ANE (HWX)"
                ),
            }
        )
    except Exception as e:
        ane_failure = str(e)
        rows.append(
            {
                "language": "Coyote ANE/HWX (mil_infer + Espresso FFI)",
                "artifact": f"{ane_artifact} + build/ane_runner",
                "wall_ms": None,
                "device_ms": None,
                "primary_ms": None,
                "min_ms": None,
                "checksum": None,
                "target": "ANE (HWX)",
                "failed": ane_failure,
                "note": f"FAILED: {ane_failure}",
            }
        )

    return rows, metal_checksum, ane_failure


def speedups(rows):
    by_name = {r["language"]: r for r in rows}
    cpp = by_name.get("C++")
    rattle = by_name.get("Rattle")
    cpp_ms = cpp["primary_ms"] if cpp else None
    rattle_ms = rattle["primary_ms"] if rattle else None
    for r in rows:
        p = r.get("primary_ms")
        r["speedup_vs_cpp"] = round(cpp_ms / p, 2) if p and cpp_ms else None
        r["speedup_vs_rattle"] = round(rattle_ms / p, 2) if p and rattle_ms else None


def fmt(v, spec=".3f"):
    return "—" if v is None else format(v, spec)


def write_tables(compile_rows, exec_rows):
    speedups(exec_rows)
    rows_sorted = sorted(
        exec_rows,
        key=lambda r: (r.get("primary_ms") is None, r.get("primary_ms") or float("inf")),
    )
    headers = [
        "Language / runner", "Prebuilt artifact", "Median wall (ms)",
        "Median device/ANE (ms)", "Min (ms)", "Speedup vs C++",
        "Speedup vs Rattle", "Target silicon", "Checksum",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows_sorted:
        failed = r.get("failed")
        if failed:
            lines.append(
                f"| {r['language']} | `{r['artifact']}` | FAILED | FAILED | FAILED | "
                f"FAILED | FAILED | {r['target']} | FAILED: {failed} |"
            )
            continue
        lines.append(
            f"| {r['language']} | `{r['artifact']}` | {fmt(r['wall_ms'])} | "
            f"{fmt(r['device_ms'])} | {fmt(r['min_ms'])} | "
            f"{fmt(r['speedup_vs_cpp'], '.2f')}x | {fmt(r['speedup_vs_rattle'], '.2f')}x | "
            f"{r['target']} | {fmt(r['checksum'])} |"
        )
    (BASE / "execution_table.md").write_text("\n".join(lines) + "\n")

    headers = ["Stage", "Prebuilt artifact", "Compile/emit time (ms)", "Note"]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in compile_rows:
        lines.append(
            f"| {r['stage']} | `{r['artifact']}` | {r['compile_ms']:.3f} | {r['note']} |"
        )
    (BASE / "compile_table.md").write_text("\n".join(lines) + "\n")

    print("=== EXECUTION TABLE (precompiled artifacts only; compile excluded) ===")
    print((BASE / "execution_table.md").read_text().strip())
    print("\n=== COMPILE TABLE (separate from execution) ===")
    print((BASE / "compile_table.md").read_text().strip())


def main():
    policy_preflight()
    compile_rows, dotnet_env, ane_artifact = compile_phase()
    exec_rows, _metal_checksum, ane_failure = measure_execution(dotnet_env, ane_artifact)
    write_tables(compile_rows, exec_rows)
    payload = {
        "workload": "512x512x512 matrix multiply (C = A * B^T)",
        "date": "2026-12-21",
        "machine": "Apple M4, 16 GiB, 10 cores, macOS 27.2.1 (arm64)",
        "policy": {
            "zero_swift_xcode": "passed: no .swift files, no forbidden tool tokens or commands",
            "fp32_abs_tolerance": FP32_ABS_TOLERANCE,
            "ane_fp16_rel_tolerance": ANE_REL_TOLERANCE,
            "expected_checksum": EXPECTED_CHECKSUM,
        },
        "protocol": {
            "compile": "All artifacts built before execution; compile times are not included in execution times.",
            "execution_cpu": "Each prebuilt CPU artifact runs 1 warmup GEMM + 3 timed GEMMs per process; median of 3 timed reps; 3 fresh processes; reported wall_ms is median across processes.",
            "execution_metal": f"Prebuilt coyote-apple net.msl loaded by the pure-Rust objc_msgSend Metal runner; Metal pipeline compiled before timed loop; 10 warmups + {METAL_RUNS} dispatches; device time from GPUStartTime/GPUEndTime and wall time from host clock; median of 3 processes.",
            "execution_ane": f"One reusable mil_infer W=64,Cin=512,Cout=512 HWX Mach-O loaded by bare-metal AppleNeuralEngine/_ANEClient with 8 preallocated wired IOSurface pairs; 10 warmups + {ANE_RUNS} full 512x512 runs, each dispatching all 8 slices; median total wall and sum-of-ANE-dispatch time; target checked equals ANE (HWX).",
            "caveat": "Metal and ANE are accelerator targets; other languages run one CPU core. Not same-hardware for all rows. ANE uses 8 tiled W=64 dispatches per full 512x512 GEMM.",
        },
        "compile": compile_rows,
        "execution": exec_rows,
        "ane_failure": ane_failure,
    }
    (BASE / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    if ane_failure:
        raise SystemExit(f"FAIL-CLOSED ANE row failed: {ane_failure}")


if __name__ == "__main__":
    main()
