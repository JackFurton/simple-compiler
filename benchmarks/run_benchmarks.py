#!/usr/bin/env python3
"""
4-Way Execution Engine Benchmark Suite for simple-compiler:
  1. Tree-Walk Interpreter   (Python AST walker)
  2. Python Bytecode VM      (Python stack VM)
  3. Native C Bytecode VM    (C11 computed-goto VM executing .langc)
  4. AOT C Native (-O2)      (C transpiler + Mark-and-Sweep GC compiled with -O2)

All timings measure pure in-process program execution time (excluding parsing,
compilation, and subprocess startup overhead) and verify exact output parity
across all 4 engines before recording results.
"""

import argparse
import json
import math
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from compiler import Compiler
from interpreter import Interpreter
from vm import VM

PROGRAMS_DIR = Path(__file__).resolve().parent / "programs"
EXEC_MS_RE = re.compile(r"EXEC_MS=([0-9.]+)")


def parse_exec_ms(stderr: str) -> float:
    m = EXEC_MS_RE.search(stderr)
    if not m:
        raise RuntimeError(f"Expected EXEC_MS=<float> in stderr, got:\n{stderr}")
    return float(m.group(1))


def fmt_ms(ms: float) -> str:
    if ms >= 100.0:
        return f"{ms:7.1f} ms"
    if ms >= 1.0:
        return f"{ms:7.2f} ms"
    return f"{ms:7.3f} ms"


def fmt_speedup(ratio: float) -> str:
    if ratio >= 100.0:
        return f"{ratio:6.0f}x"
    if ratio >= 10.0:
        return f"{ratio:6.1f}x"
    return f"{ratio:6.2f}x"


def bench_interpreter(compiler: Compiler, source: str, runs: int) -> Tuple[float, List[str]]:
    ast = compiler.parse(source)
    times: List[float] = []
    last_out: List[str] = []

    # Warmup + measured runs
    for i in range(runs + 1):
        out: List[str] = []
        interp = Interpreter(output_callback=lambda x, o=out: o.append(str(x)))
        t0 = time.perf_counter()
        interp.interpret(ast)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if i > 0:
            times.append(elapsed_ms)
        last_out = out

    return statistics.median(times), last_out


def bench_python_vm(compiler: Compiler, source: str, runs: int) -> Tuple[float, List[str]]:
    fn = compiler.compile(source, optimize=True)
    times: List[float] = []
    last_out: List[str] = []

    for i in range(runs + 1):
        out: List[str] = []
        vm = VM(output_callback=lambda x, o=out: o.append(str(x)))
        t0 = time.perf_counter()
        vm.interpret(fn)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if i > 0:
            times.append(elapsed_ms)
        last_out = out

    return statistics.median(times), last_out


def bench_c_vm(compiler: Compiler, c_vm_bin: str, prog_path: Path, tmpdir: Path, runs: int) -> Tuple[float, List[str]]:
    langc_path = tmpdir / f"{prog_path.stem}.langc"
    compiler.compile_to_file(str(prog_path), str(langc_path), optimize=True)

    times: List[float] = []
    last_out: List[str] = []

    for i in range(runs + 1):
        proc = subprocess.run([c_vm_bin, "--time", str(langc_path)], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"C-VM failed on {prog_path.name}:\n{proc.stderr}")
        elapsed_ms = parse_exec_ms(proc.stderr)
        if i > 0:
            times.append(elapsed_ms)
        last_out = proc.stdout.splitlines()

    return statistics.median(times), last_out


def bench_aot_c(compiler: Compiler, cc: str, prog_path: Path, tmpdir: Path, runs: int) -> Tuple[float, List[str]]:
    src_copy = tmpdir / prog_path.name
    src_copy.write_text(prog_path.read_text(encoding="utf-8"), encoding="utf-8")
    bin_path = tmpdir / f"{prog_path.stem}_native"

    compiler.build_native(
        str(src_copy),
        str(bin_path),
        optimize=True,
        cc=cc,
        extra_cflags=["-O2", "-DBENCH_TIME"],
    )

    times: List[float] = []
    last_out: List[str] = []

    for i in range(runs + 1):
        proc = subprocess.run([str(bin_path)], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"AOT C binary failed on {prog_path.name}:\n{proc.stderr}")
        elapsed_ms = parse_exec_ms(proc.stderr)
        if i > 0:
            times.append(elapsed_ms)
        last_out = proc.stdout.splitlines()

    return statistics.median(times), last_out


def geomean(values: List[float]) -> float:
    return math.exp(sum(math.log(v) for v in values) / len(values))


def print_terminal_table(results: List[Dict]) -> None:
    print()
    print("=" * 110)
    print("  simple-compiler 4-Way Execution Engine Benchmark Showdown (median pure execution time)")
    print("=" * 110)
    header = (
        f"  {'Benchmark':<20} | {'Interp (Py)':>10} | {'Py VM':>10} | {'C VM (.langc)':>13} | "
        f"{'AOT C (-O2)':>11} | {'C-VM/PyVM':>9} | {'AOT/PyVM':>8} | {'AOT/Interp':>10}"
    )
    print(header)
    print("-" * 110)

    cvm_vs_pyvm: List[float] = []
    aot_vs_pyvm: List[float] = []
    aot_vs_interp: List[float] = []

    for r in results:
        sp_cvm = r["py_vm_ms"] / r["c_vm_ms"]
        sp_aot_vm = r["py_vm_ms"] / r["aot_c_ms"]
        sp_aot_int = r["interp_ms"] / r["aot_c_ms"]
        cvm_vs_pyvm.append(sp_cvm)
        aot_vs_pyvm.append(sp_aot_vm)
        aot_vs_interp.append(sp_aot_int)

        print(
            f"  {r['name']:<20} | {fmt_ms(r['interp_ms']):>10} | {fmt_ms(r['py_vm_ms']):>10} | "
            f"{fmt_ms(r['c_vm_ms']):>13} | {fmt_ms(r['aot_c_ms']):>11} | "
            f"{fmt_speedup(sp_cvm):>9} | {fmt_speedup(sp_aot_vm):>8} | {fmt_speedup(sp_aot_int):>10}"
        )

    print("-" * 110)
    print(
        f"  {'GEOMETRIC MEAN':<20} | {'':>10} | {'':>10} | {'':>13} | {'':>11} | "
        f"{fmt_speedup(geomean(cvm_vs_pyvm)):>9} | {fmt_speedup(geomean(aot_vs_pyvm)):>8} | "
        f"{fmt_speedup(geomean(aot_vs_interp)):>10}"
    )
    print("=" * 110)
    print()


def print_markdown_table(results: List[Dict]) -> None:
    print("| Benchmark | Interpreter (Py) | Python VM | Native C VM (`.langc`) | AOT C (`-O2`) | C VM vs Py VM | AOT C vs Py VM | AOT C vs Interp |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")

    cvm_vs_pyvm: List[float] = []
    aot_vs_pyvm: List[float] = []
    aot_vs_interp: List[float] = []

    for r in results:
        sp_cvm = r["py_vm_ms"] / r["c_vm_ms"]
        sp_aot_vm = r["py_vm_ms"] / r["aot_c_ms"]
        sp_aot_int = r["interp_ms"] / r["aot_c_ms"]
        cvm_vs_pyvm.append(sp_cvm)
        aot_vs_pyvm.append(sp_aot_vm)
        aot_vs_interp.append(sp_aot_int)
        print(
            f"| `{r['name']}` | {fmt_ms(r['interp_ms']).strip()} | {fmt_ms(r['py_vm_ms']).strip()} | "
            f"{fmt_ms(r['c_vm_ms']).strip()} | {fmt_ms(r['aot_c_ms']).strip()} | "
            f"**{fmt_speedup(sp_cvm).strip()}** | **{fmt_speedup(sp_aot_vm).strip()}** | **{fmt_speedup(sp_aot_int).strip()}** |"
        )

    print(
        f"| **Geometric Mean** | — | — | — | — | "
        f"**{fmt_speedup(geomean(cvm_vs_pyvm)).strip()}** | "
        f"**{fmt_speedup(geomean(aot_vs_pyvm)).strip()}** | "
        f"**{fmt_speedup(geomean(aot_vs_interp)).strip()}** |"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 4-way execution engine benchmarks for simple-compiler")
    parser.add_argument("--runs", type=int, default=3, help="Number of timed runs per engine (default: 3)")
    parser.add_argument("--filter", type=str, default="", help="Only run benchmarks whose filename contains this substring")
    parser.add_argument("--markdown", action="store_true", help="Output results as a GitHub Markdown table")
    parser.add_argument("--json", action="store_true", help="Output raw results as JSON")
    args = parser.parse_args()

    cc = shutil.which("clang") or shutil.which("gcc")
    if not cc:
        print("Error: clang or gcc is required to run C VM and AOT C benchmarks.", file=sys.stderr)
        return 1

    compiler = Compiler()
    c_vm_bin = compiler.ensure_c_vm_built(cc=cc)

    programs = sorted(PROGRAMS_DIR.glob("*.lang"))
    if args.filter:
        programs = [p for p in programs if args.filter in p.name]
    if not programs:
        print(f"No benchmark programs matched filter '{args.filter}'", file=sys.stderr)
        return 1

    results: List[Dict] = []

    with tempfile.TemporaryDirectory() as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        for prog in programs:
            name = re.sub(r"^\d+_", "", prog.stem)
            source = prog.read_text(encoding="utf-8")

            if not args.json and not args.markdown:
                print(f"Running {name}...", end="", flush=True)

            interp_ms, interp_out = bench_interpreter(compiler, source, args.runs)
            py_vm_ms, py_vm_out = bench_python_vm(compiler, source, args.runs)
            c_vm_ms, c_vm_out = bench_c_vm(compiler, c_vm_bin, prog, tmpdir, args.runs)
            aot_c_ms, aot_c_out = bench_aot_c(compiler, cc, prog, tmpdir, args.runs)

            # Verify exact output parity across all 4 execution engines
            if not (interp_out == py_vm_out == c_vm_out == aot_c_out):
                raise AssertionError(
                    f"Output mismatch on {prog.name}:\n"
                    f"  Interpreter: {interp_out}\n"
                    f"  Python VM:   {py_vm_out}\n"
                    f"  C VM:        {c_vm_out}\n"
                    f"  AOT C:       {aot_c_out}"
                )

            if not args.json and not args.markdown:
                print(f" done (output={py_vm_out})")

            results.append({
                "name": name,
                "output": py_vm_out,
                "interp_ms": round(interp_ms, 6),
                "py_vm_ms": round(py_vm_ms, 6),
                "c_vm_ms": round(c_vm_ms, 6),
                "aot_c_ms": round(aot_c_ms, 6),
                "c_vm_vs_py_vm": round(py_vm_ms / c_vm_ms, 2),
                "aot_c_vs_py_vm": round(py_vm_ms / aot_c_ms, 2),
                "aot_c_vs_interp": round(interp_ms / aot_c_ms, 2),
            })

    if args.json:
        print(json.dumps(results, indent=2))
    elif args.markdown:
        print_markdown_table(results)
    else:
        print_terminal_table(results)

    return 0


if __name__ == "__main__":
    sys.exit(main())
