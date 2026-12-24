#!/usr/bin/env python3
"""
Mini-Accelerator Hardware Benchmark Showdown:
  1. Scalar C          (-O2 -fno-tree-vectorize)
  2. ARM NEON SIMD C   (-O3 + explicit <arm_neon.h> 4-wide FMA + 64x64 cache tiling)
  3. Apple Silicon GPU (Metal .metal shaders + 16x16 threadgroup shared-memory tiling)
  4. Mini-Trainium Sim (NKI HBM <-> SBUF/PSUM DMA + Systolic Array Roofline Analysis)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from accel import Tensor, execute, metal_available, metal_device_name


def fmt_ms(ms: float) -> str:
    if ms >= 100.0:
        return f"{ms:7.1f} ms"
    if ms >= 1.0:
        return f"{ms:7.2f} ms"
    return f"{ms:7.3f} ms"


def fmt_x(ratio: float) -> str:
    if ratio >= 100.0:
        return f"{ratio:6.0f}x"
    if ratio >= 10.0:
        return f"{ratio:6.1f}x"
    return f"{ratio:6.2f}x"


def build_workloads():
    # 1. Fused Elementwise Chain (4M float32 = 16 MB per tensor — classic memory-bound fusion showcase!)
    n_ew = 2_000_000
    a1 = Tensor.randn((n_ew,), seed=1, name="a")
    b1 = Tensor.randn((n_ew,), seed=2, name="b")
    c1 = Tensor.randn((n_ew,), seed=3, name="c")
    ew_fused = ((a1 * b1 + c1).relu() * 0.5 + 1.0).sqrt()

    # 2. 512x512 Matmul (268 MFLOPs)
    m512_a = Tensor.randn((512, 512), seed=10, scale=0.05, name="A512")
    m512_b = Tensor.randn((512, 512), seed=11, scale=0.05, name="B512")
    mm512 = m512_a @ m512_b

    # 3. 512x512 Fused MLP Layer: relu(X @ W + bias)
    bias512 = Tensor.randn((512,), seed=12, scale=0.1, name="bias512")
    mlp512 = (m512_a @ m512_b + bias512).relu()

    # 4. 1024x1024 Fused MLP Layer (2.15 GFLOPs — compute-bound showcase!)
    m1024_a = Tensor.randn((1024, 1024), seed=20, scale=0.03, name="A1024")
    m1024_b = Tensor.randn((1024, 1024), seed=21, scale=0.03, name="B1024")
    bias1024 = Tensor.randn((1024,), seed=22, scale=0.1, name="bias1024")
    mlp1024 = (m1024_a @ m1024_b + bias1024).relu()

    # 5. Row-wise Softmax [1024, 512] (reductions + exp + broadcast div)
    logits = Tensor.randn((1024, 512), seed=30, name="logits")
    smax = logits.softmax()

    return [
        ("fused_ew_2M", ew_fused, 5),
        ("matmul_512", mm512, 3),
        ("mlp_fused_512", mlp512, 3),
        ("mlp_fused_1024", mlp1024, 2),
        ("softmax_1024x512", smax, 5),
    ]


def main():
    parser = argparse.ArgumentParser(description="Run Mini-Accelerator Hardware Benchmarks")
    parser.add_argument("--markdown", action="store_true", help="Output GitHub Markdown table")
    args = parser.parse_args()

    has_metal = metal_available()
    gpu_label = f"Metal ({metal_device_name()})" if has_metal else "Metal (N/A)"
    workloads = build_workloads()

    rows = []
    for name, tensor, iters in workloads:
        if not args.markdown:
            print(f"Benchmarking {name}...", end="", flush=True)

        # Unfused vs Fused C Scalar to show fusion impact on elementwise/MLP
        r_scalar = execute(tensor, backend="c_scalar", fuse=True, warmup=1, iters=iters)
        r_neon = execute(tensor, backend="c_neon", fuse=True, warmup=1, iters=iters)
        r_trn = execute(tensor, backend="trainium", fuse=True)
        assert r_trn.trainium_profile is not None
        p = r_trn.trainium_profile

        # Verify numerical parity
        diff_neon = r_scalar.max_abs_diff(r_neon)
        assert diff_neon < 1e-2, f"NEON mismatch on {name}: {diff_neon}"

        metal_ms = None
        if has_metal:
            r_metal = execute(tensor, backend="metal", fuse=True, warmup=2, iters=max(3, iters))
            diff_metal = r_scalar.max_abs_diff(r_metal)
            assert diff_metal < 1e-2, f"Metal mismatch on {name}: {diff_metal}"
            metal_ms = r_metal.exec_ms

        rows.append({
            "name": name,
            "kernels": r_scalar.schedule.stats.fused_kernels,
            "raw_ops": r_scalar.schedule.stats.raw_compute_ops,
            "scalar_ms": r_scalar.exec_ms,
            "neon_ms": r_neon.exec_ms,
            "metal_ms": metal_ms,
            "trn_ms": p.simulated_ms,
            "ai": p.arithmetic_intensity,
            "bottleneck": p.bottleneck,
            "gflops": p.total_flops / 1e9,
        })
        if not args.markdown:
            print(" done")

    if args.markdown:
        print(f"| Workload | Ops→Kernels | Scalar C | ARM NEON SIMD | {gpu_label} | NEON/Scalar | Metal/Scalar | Trainium AI (FLOP/B) | Roofline |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in rows:
            m_str = fmt_ms(r["metal_ms"]).strip() if r["metal_ms"] is not None else "N/A"
            m_sp = f"**{fmt_x(r['scalar_ms'] / r['metal_ms']).strip()}**" if r["metal_ms"] else "N/A"
            n_sp = f"**{fmt_x(r['scalar_ms'] / r['neon_ms']).strip()}**"
            print(
                f"| `{r['name']}` | {r['raw_ops']}→{r['kernels']} | {fmt_ms(r['scalar_ms']).strip()} | "
                f"{fmt_ms(r['neon_ms']).strip()} | {m_str} | {n_sp} | {m_sp} | "
                f"{r['ai']:.1f} | {r['bottleneck']} |"
            )
    else:
        print()
        print("=" * 124)
        print(f"  Mini-Accelerator Hardware Showdown | GPU: {gpu_label}")
        print("=" * 124)
        print(
            f"  {'Workload':<18} | {'Ops->K':>6} | {'Scalar C':>10} | {'ARM NEON':>10} | "
            f"{'Metal GPU':>10} | {'NEON/Sc':>7} | {'GPU/Sc':>7} | {'Trn Sim':>10} | {'AI (F/B)':>8} | {'Roofline'}"
        )
        print("-" * 124)
        for r in rows:
            m_str = fmt_ms(r["metal_ms"]) if r["metal_ms"] is not None else "       N/A"
            m_sp = fmt_x(r["scalar_ms"] / r["metal_ms"]) if r["metal_ms"] else "    N/A"
            n_sp = fmt_x(r["scalar_ms"] / r["neon_ms"])
            ops_k = f"{r['raw_ops']}->{r['kernels']}"
            print(
                f"  {r['name']:<18} | {ops_k:>6} | "
                f"{fmt_ms(r['scalar_ms']):>10} | {fmt_ms(r['neon_ms']):>10} | {m_str:>10} | "
                f"{n_sp:>7} | {m_sp:>7} | {fmt_ms(r['trn_ms']):>10} | {r['ai']:8.2f} | {r['bottleneck']}"
            )
        print("=" * 124)
        print()


if __name__ == "__main__":
    main()
