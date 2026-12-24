#!/usr/bin/env python3
"""
Interactive walkthrough of the Mini-Accelerator Stack (tinygrad + AWS Trainium/NKI style).
Shows how ONE lazy Python tensor expression lowers through:
  1. Lazy Tensor IR DAG
  2. Operator Fusion & Matmul Epilogue Fusion
  3. ARM NEON SIMD C codegen
  4. Apple Silicon Metal GPU (.metal) shader codegen
  5. Mini-Trainium / NKI SRAM+DMA ISA & Roofline diagnostics
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from accel import Tensor, compile_schedule, execute, inspect_codegen, metal_available, metal_device_name


def main():
    print("=" * 72)
    print("  simple-compiler Mini-Accelerator Stack Demo (MLP Layer: relu(X @ W + b))")
    print("=" * 72)

    X = Tensor.randn((128, 128), seed=1, scale=0.1, name="X")
    W = Tensor.randn((128, 128), seed=2, scale=0.1, name="W")
    b = Tensor.randn((128,), seed=3, scale=0.1, name="bias")

    # Lazy graph construction — zero compute happens yet!
    Y = (X @ W + b).relu()

    print("\n--- 1. Lazy Tensor IR (Before Fusion) ---")
    print(Y.graph_str())

    print("\n--- 2. After Operator & Matmul-Epilogue Fusion ---")
    sched = compile_schedule(Y.node, fuse=True)
    print(sched.summary())

    print("\n--- 3. Generated Apple Metal GPU Shader (.metal) ---")
    print(inspect_codegen(Y, backend="metal"))

    print("--- 4. Mini-Trainium / NKI Tiled SRAM+DMA Schedule & Roofline ---")
    res_trn = execute(Y, backend="trainium", fuse=True)
    assert res_trn.trainium_profile is not None
    print(res_trn.trainium_profile.format_isa(max_lines=16))
    print()
    print(res_trn.trainium_profile.format_report())

    print("\n--- 5. Live Execution & Numerical Verification ---")
    res_scalar = execute(Y, backend="c_scalar", warmup=1, iters=5)
    res_neon = execute(Y, backend="c_neon", warmup=1, iters=5)
    print(f"  Scalar C:       {res_scalar.exec_ms:.4f} ms")
    print(f"  ARM NEON SIMD:  {res_neon.exec_ms:.4f} ms  (max_diff={res_scalar.max_abs_diff(res_neon):.2e})")
    if metal_available():
        res_metal = execute(Y, backend="metal", warmup=2, iters=10)
        print(f"  Metal ({metal_device_name()}): {res_metal.exec_ms:.4f} ms  (max_diff={res_scalar.max_abs_diff(res_metal):.2e})")
    else:
        print("  Metal GPU:      (not available on this OS)")


if __name__ == "__main__":
    main()
