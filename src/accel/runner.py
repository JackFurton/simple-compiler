"""
Unified Execution Runner for all 4 Mini-Accelerator Backends:
  - 'c_scalar'  : Scalar C baseline (-O2 -fno-tree-vectorize)
  - 'c_neon'    : ARM NEON SIMD + cache-tiled FMA C (-O3)
  - 'metal'     : Apple Silicon GPU (Metal Shading Language .metal)
  - 'trainium'  : Mini-Trainium / NKI SRAM+DMA Compiler & Cycle Simulator
"""

from __future__ import annotations

import array
from dataclasses import dataclass
from typing import List, Optional, Tuple

from .c_backend import generate_c_source, run_c_backend
from .ir import Tensor
from .metal_backend import generate_metal_source, metal_available, metal_device_name, run_metal_backend
from .optimizer import CompiledSchedule, compile_schedule
from .trainium_sim import NeuronCoreSpec, TrainiumProfile, lower_to_trainium, run_trainium_simulator


@dataclass
class ExecutionResult:
    backend: str
    shape: Tuple[int, ...]
    data: array.array
    exec_ms: float
    schedule: CompiledSchedule
    generated_code: str
    trainium_profile: Optional[TrainiumProfile] = None

    def to_list(self) -> List[float]:
        return list(self.data)

    def max_abs_diff(self, other: "ExecutionResult") -> float:
        if len(self.data) != len(other.data):
            raise ValueError(f"Size mismatch: {len(self.data)} vs {len(other.data)}")
        return max((abs(a - b) for a, b in zip(self.data, other.data)), default=0.0)


def execute(
    tensor: Tensor,
    backend: str = "c_neon",
    fuse: bool = True,
    warmup: int = 0,
    iters: int = 1,
    trainium_spec: Optional[NeuronCoreSpec] = None,
) -> ExecutionResult:
    schedule = compile_schedule(tensor.node, fuse=fuse)

    # Trivial passthrough if the root is an INPUT node with no compute kernels
    if not schedule.kernels:
        assert tensor.node.data is not None
        out = array.array("f", tensor.node.data)
        return ExecutionResult(
            backend=backend,
            shape=tensor.shape,
            data=out,
            exec_ms=0.0,
            schedule=schedule,
            generated_code="// passthrough input buffer",
        )

    if backend == "c_scalar":
        out, ms, code = run_c_backend(schedule, use_neon=False, warmup=warmup, iters=iters)
        return ExecutionResult(backend, tensor.shape, out, ms, schedule, code)

    if backend == "c_neon":
        out, ms, code = run_c_backend(schedule, use_neon=True, warmup=warmup, iters=iters)
        return ExecutionResult(backend, tensor.shape, out, ms, schedule, code)

    if backend == "metal":
        out, ms, code = run_metal_backend(schedule, warmup=warmup, iters=iters)
        return ExecutionResult(backend, tensor.shape, out, ms, schedule, code)

    if backend == "trainium":
        out, sim_ms, profile = run_trainium_simulator(schedule, spec=trainium_spec)
        return ExecutionResult(
            backend=backend,
            shape=tensor.shape,
            data=out,
            exec_ms=sim_ms,
            schedule=schedule,
            generated_code=profile.format_isa(max_lines=40),
            trainium_profile=profile,
        )

    raise ValueError(f"Unknown backend '{backend}'. Choose from: c_scalar, c_neon, metal, trainium")


def inspect_codegen(tensor: Tensor, backend: str = "metal", fuse: bool = True) -> str:
    schedule = compile_schedule(tensor.node, fuse=fuse)
    if backend == "c_scalar":
        return generate_c_source(schedule, use_neon=False)
    if backend == "c_neon":
        return generate_c_source(schedule, use_neon=True)
    if backend == "metal":
        return generate_metal_source(schedule)
    if backend == "trainium":
        profile = lower_to_trainium(schedule)
        return profile.format_isa(max_lines=50) + "\n\n" + profile.format_report()
    raise ValueError(f"Unknown backend '{backend}'")
