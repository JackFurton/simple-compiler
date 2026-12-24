#!/usr/bin/env python3

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from accel import (
    Tensor,
    compile_schedule,
    execute,
    inspect_codegen,
    metal_available,
    NeuronCoreSpec,
)


class TestMiniAcceleratorStack(unittest.TestCase):
    def _backends(self):
        b = ["c_scalar", "c_neon", "trainium"]
        if metal_available():
            b.append("metal")
        return b

    def test_operator_fusion_eliminates_intermediates(self):
        a = Tensor.randn((1024,), seed=1, name="a")
        b = Tensor.randn((1024,), seed=2, name="b")
        c = Tensor.randn((1024,), seed=3, name="c")

        # 5 elementwise ops: mul -> add -> relu -> mul -> tanh
        y = ((a * b + c).relu() * 0.5).tanh()

        unfused = compile_schedule(y.node, fuse=False)
        fused = compile_schedule(y.node, fuse=True)

        self.assertEqual(unfused.stats.fused_kernels, 5)
        self.assertEqual(fused.stats.fused_kernels, 1)
        self.assertEqual(fused.stats.fused_intermediate_bytes, 0)
        self.assertGreater(fused.stats.eliminated_bytes, 0)

        ref = execute(y, backend="c_scalar", fuse=False)
        for backend in self._backends():
            res = execute(y, backend=backend, fuse=True)
            self.assertLess(ref.max_abs_diff(res), 1e-4, f"{backend} diverged on fused elementwise")

    def test_matmul_and_fused_epilogue_all_backends(self):
        # Non-multiple of 16 dimensions to exercise tile boundary padding!
        x = Tensor.randn((37, 53), seed=10, scale=0.2, name="X")
        w = Tensor.randn((53, 41), seed=11, scale=0.2, name="W")
        bias = Tensor.randn((41,), seed=12, scale=0.1, name="bias")

        y = (x @ w + bias).relu()

        fused = compile_schedule(y.node, fuse=True)
        self.assertEqual(fused.stats.fused_kernels, 1)
        self.assertEqual(fused.kernels[0].kind, "MATMUL")
        self.assertEqual(len(fused.kernels[0].epilogue_nodes), 2)  # add + relu

        ref = execute(y, backend="c_scalar", fuse=False)
        for backend in self._backends():
            res = execute(y, backend=backend, fuse=True)
            self.assertEqual(res.shape, (37, 41))
            self.assertLess(ref.max_abs_diff(res), 1e-3, f"{backend} diverged on fused matmul epilogue")

    def test_softmax_end_to_end_all_backends(self):
        logits = Tensor.randn((24, 67), seed=21, name="logits")
        probs = logits.softmax()

        ref = execute(probs, backend="c_scalar", fuse=True)
        # Verify each row sums to 1.0
        for r in range(24):
            row_sum = sum(ref.data[r * 67 : (r + 1) * 67])
            self.assertAlmostEqual(row_sum, 1.0, places=4)

        for backend in self._backends():
            res = execute(probs, backend=backend, fuse=True)
            self.assertLess(ref.max_abs_diff(res), 1e-4, f"{backend} diverged on softmax")

    def test_trainium_fusion_boosts_arithmetic_intensity(self):
        a = Tensor.randn((256, 256), seed=1, name="A")
        b = Tensor.randn((256, 256), seed=2, name="B")
        bias = Tensor.randn((256,), seed=3, name="bias")

        mlp = (a @ b + bias).relu()

        res_unfused = execute(mlp, backend="trainium", fuse=False)
        res_fused = execute(mlp, backend="trainium", fuse=True)

        p_unfused = res_unfused.trainium_profile
        p_fused = res_fused.trainium_profile
        assert p_unfused is not None and p_fused is not None

        # Fusing bias + ReLU into PSUM eliminates HBM round-trips!
        self.assertLess(p_fused.total_hbm_bytes, p_unfused.total_hbm_bytes)
        self.assertGreater(p_fused.arithmetic_intensity, p_unfused.arithmetic_intensity)
        self.assertGreater(p_fused.serial_cycles, p_fused.pipelined_cycles)
        self.assertGreater(p_fused.peak_sbuf_bytes, 0)
        self.assertGreater(p_fused.peak_psum_bytes, 0)

    def test_codegen_inspection_all_targets(self):
        x = Tensor.randn((32, 32), seed=5, name="X")
        w = Tensor.randn((32, 32), seed=6, name="W")
        b = Tensor.randn((32,), seed=7, name="b")
        y = (x @ w + b).relu()

        c_neon = inspect_codegen(y, backend="c_neon")
        msl = inspect_codegen(y, backend="metal")
        nki = inspect_codegen(y, backend="trainium")

        self.assertIn("vfmaq_f32", c_neon)
        self.assertIn("threadgroup float As[16][16]", msl)
        self.assertIn("threadgroup_barrier", msl)
        self.assertIn("DMA_LOAD", nki)
        self.assertIn("TENSOR_MATMUL", nki)
        self.assertIn("Roofline", nki)


if __name__ == "__main__":
    unittest.main()
