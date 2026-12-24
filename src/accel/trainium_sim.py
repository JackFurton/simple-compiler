"""
Mini-Trainium / NKI-Style Accelerator Compiler & Cycle-Accurate Roofline Simulator.

Models an AWS Trainium NeuronCore architecture:
  - Off-chip HBM (High-Bandwidth Memory): large capacity, finite bandwidth
  - On-chip SBUF (State Buffer SRAM): fast scratchpad for input/vector tiles
  - On-chip PSUM (Partial Sum SRAM): accumulator buffer fed by Tensor Engine
  - Tensor Engine (Systolic Array): tiled matrix multiplication (SBUF x SBUF -> PSUM)
  - Vector Engine (SIMD ALU): elementwise / fused epilogue / reduction ops on SRAM tiles
  - DMA Engine: explicit HBM <-> SBUF / PSUM transfers with double-buffered overlap

Lowers any CompiledSchedule into a concrete NKI-style ISA instruction stream,
tracks peak SRAM utilization, simulates cycles & DMA/compute overlap, and
computes Arithmetic Intensity + Roofline bottleneck diagnostics.
"""

from __future__ import annotations

import array
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .c_backend import run_c_backend
from .ir import IRNode
from .optimizer import CompiledSchedule, ScheduledKernel


@dataclass
class NeuronCoreSpec:
    name: str = "Mini-NeuronCore-v2"
    clock_ghz: float = 1.5
    hbm_bw_gb_s: float = 800.0         # GB/s off-chip HBM bandwidth
    dma_setup_cycles: int = 80         # Fixed setup latency per DMA transfer
    sbuf_capacity_bytes: int = 24 * 1024 * 1024   # 24 MB SBUF SRAM
    psum_capacity_bytes: int = 2 * 1024 * 1024    # 2 MB PSUM SRAM
    pe_rows: int = 64                  # Systolic array height (64x64 PE array)
    pe_cols: int = 64                  # Systolic array width
    vec_lanes: int = 1024              # Vector Engine (128 partitions x 8 float32 SIMD lanes)
    tile_m: int = 64                   # Default M tile for SBUF/PSUM
    tile_n: int = 64                   # Default N tile
    tile_k: int = 64                   # Default K tile
    vec_tile_elems: int = 16384        # 64 KB vector tile in SBUF

    @property
    def hbm_bytes_per_cycle(self) -> float:
        # GB/s / GHz = bytes / cycle
        return self.hbm_bw_gb_s / self.clock_ghz

    @property
    def tensor_flops_per_cycle(self) -> float:
        return float(2 * self.pe_rows * self.pe_cols)

    @property
    def vector_flops_per_cycle(self) -> float:
        return float(self.vec_lanes)

    @property
    def tensor_peak_tflops(self) -> float:
        return (self.tensor_flops_per_cycle * self.clock_ghz) / 1000.0

    @property
    def tensor_ridge_point(self) -> float:
        return self.tensor_flops_per_cycle / self.hbm_bytes_per_cycle

    @property
    def vector_ridge_point(self) -> float:
        return self.vector_flops_per_cycle / self.hbm_bytes_per_cycle


@dataclass
class NKIInstruction:
    opcode: str        # DMA_LOAD, DMA_STORE, TENSOR_MATMUL, VEC_OP, VEC_REDUCE
    engine: str        # DMA, TENSOR, VECTOR
    desc: str
    hbm_bytes: int = 0
    flops: int = 0
    cycles: int = 0
    sbuf_live_bytes: int = 0
    psum_live_bytes: int = 0

    def format(self) -> str:
        extras = []
        if self.hbm_bytes:
            extras.append(f"hbm={self.hbm_bytes}B")
        if self.flops:
            extras.append(f"flops={self.flops}")
        extras.append(f"cyc={self.cycles}")
        return f"  {self.opcode:<14} {self.desc:<54} ; {', '.join(extras)}"


@dataclass
class TrainiumProfile:
    spec: NeuronCoreSpec
    instructions: List[NKIInstruction]
    total_flops: int
    total_hbm_bytes: int
    dma_cycles: int
    tensor_cycles: int
    vector_cycles: int
    serial_cycles: int
    pipelined_cycles: int
    peak_sbuf_bytes: int
    peak_psum_bytes: int
    has_matmul: bool
    op_counts: Dict[str, int] = field(default_factory=dict)

    @property
    def arithmetic_intensity(self) -> float:
        if self.total_hbm_bytes == 0:
            return 0.0
        return self.total_flops / float(self.total_hbm_bytes)

    @property
    def simulated_ms(self) -> float:
        # cycles / (GHz * 1e6) = ms
        return self.pipelined_cycles / (self.spec.clock_ghz * 1e6)

    @property
    def achieved_tflops(self) -> float:
        if self.simulated_ms <= 0:
            return 0.0
        return (self.total_flops / (self.simulated_ms * 1e-3)) / 1e12

    @property
    def achieved_bw_gb_s(self) -> float:
        if self.simulated_ms <= 0:
            return 0.0
        return (self.total_hbm_bytes / (self.simulated_ms * 1e-3)) / 1e9

    @property
    def ridge_point(self) -> float:
        return self.spec.tensor_ridge_point if self.has_matmul else self.spec.vector_ridge_point

    @property
    def bottleneck(self) -> str:
        return "COMPUTE-BOUND" if self.arithmetic_intensity >= self.ridge_point else "MEMORY-BOUND"

    def format_isa(self, max_lines: int = 30) -> str:
        lines = [f"Mini-Trainium NKI ISA ({len(self.instructions)} instructions):"]
        shown = self.instructions[:max_lines]
        for ins in shown:
            lines.append(ins.format())
        if len(self.instructions) > max_lines:
            lines.append(f"  ... ({len(self.instructions) - max_lines} more instructions omitted)")
        return "\n".join(lines)

    def format_report(self) -> str:
        overlap_gain = self.serial_cycles / max(1, self.pipelined_cycles)
        sbuf_pct = 100.0 * self.peak_sbuf_bytes / self.spec.sbuf_capacity_bytes
        psum_pct = 100.0 * self.peak_psum_bytes / self.spec.psum_capacity_bytes
        lines = [
            f"=== {self.spec.name} Roofline & SRAM Report ===",
            f"  Instructions:        {len(self.instructions):,} total "
            f"(DMA_LOAD={self.op_counts.get('DMA_LOAD', 0)}, "
            f"DMA_STORE={self.op_counts.get('DMA_STORE', 0)}, "
            f"MATMUL={self.op_counts.get('TENSOR_MATMUL', 0)}, "
            f"VEC={self.op_counts.get('VEC_OP', 0) + self.op_counts.get('VEC_REDUCE', 0)})",
            f"  Total FLOPs:         {self.total_flops / 1e6:,.2f} MFLOPs",
            f"  HBM Traffic:         {self.total_hbm_bytes / (1024 * 1024):.3f} MB ({self.total_hbm_bytes:,} bytes)",
            f"  Arithmetic Intensity:{self.arithmetic_intensity:8.2f} FLOPs/byte  (Ridge: {self.ridge_point:.2f} FLOPs/byte)",
            f"  Bottleneck:          {self.bottleneck}",
            f"  Engine Cycles:       DMA={self.dma_cycles:,} | Tensor={self.tensor_cycles:,} | Vector={self.vector_cycles:,}",
            f"  Pipelined Cycles:    {self.pipelined_cycles:,} ({overlap_gain:.2f}x overlap vs {self.serial_cycles:,} serial)",
            f"  Simulated Time:      {self.simulated_ms:.4f} ms  ({self.achieved_tflops:.2f} TFLOP/s, {self.achieved_bw_gb_s:.1f} GB/s HBM)",
            f"  Peak On-Chip SRAM:   SBUF={self.peak_sbuf_bytes / 1024:.1f} KB ({sbuf_pct:.2f}%) | PSUM={self.peak_psum_bytes / 1024:.1f} KB ({psum_pct:.2f}%)",
        ]
        return "\n".join(lines)


def _flops_for_ew_nodes(nodes: List[IRNode], count: int) -> Tuple[int, float]:
    """Return (total_flops, weighted_vec_ops_per_elem) for an elementwise chain."""
    flops_per_elem = 0
    cost_weight = 0.0
    for n in nodes:
        if n.op == "UNARY":
            fn = n.attrs["fn"]
            if fn in ("exp", "tanh", "sigmoid", "sqrt"):
                flops_per_elem += 4
                cost_weight += 4.0  # Transcendental SFU takes ~4x cycles
            else:
                flops_per_elem += 1
                cost_weight += 1.0
        elif n.op == "BINARY":
            flops_per_elem += 1
            cost_weight += 1.0
    return flops_per_elem * count, max(1.0, cost_weight)


def _dma_cycles(spec: NeuronCoreSpec, nbytes: int) -> int:
    return spec.dma_setup_cycles + int(math.ceil(nbytes / spec.hbm_bytes_per_cycle))


def lower_to_trainium(schedule: CompiledSchedule, spec: Optional[NeuronCoreSpec] = None) -> TrainiumProfile:
    """Lower a CompiledSchedule into tiled NKI instructions and simulate cycles."""
    spec = spec or NeuronCoreSpec()
    instructions: List[NKIInstruction] = []
    peak_sbuf = 0
    peak_psum = 0
    total_flops = 0
    total_hbm = 0
    dma_cycles = 0
    tensor_cycles = 0
    vector_cycles = 0
    pipelined_cycles = 0
    has_matmul = False

    for k in schedule.kernels:
        if k.kind == "MATMUL":
            has_matmul = True
            mm = k.matmul_node
            assert mm is not None
            M, K, N = mm.attrs["M"], mm.attrs["K"], mm.attrs["N"]
            a_node, b_node = mm.inputs
            out_node = k.output_node
            tm, tn, tk = spec.tile_m, spec.tile_n, spec.tile_k

            # Identify any side-input buffers needed for fused epilogue (e.g. bias)
            epilogue_side_inputs = [
                inp for inp in k.external_inputs if inp.node_id not in (a_node.node_id, b_node.node_id)
            ]

            for m0 in range(0, M, tm):
                m_sz = min(tm, M - m0)
                for n0 in range(0, N, tn):
                    n_sz = min(tn, N - n0)
                    psum_bytes = m_sz * n_sz * 4
                    peak_psum = max(peak_psum, psum_bytes)

                    # Double-buffered K-loop: overlap DMA_LOAD of next K-tile with TENSOR_MATMUL of current tile
                    k_tile_dma_total = 0
                    k_tile_compute_total = 0
                    for k0 in range(0, K, tk):
                        k_sz = min(tk, K - k0)
                        a_bytes = m_sz * k_sz * 4
                        b_bytes = k_sz * n_sz * 4
                        # Double buffering holds 2x tiles in SBUF
                        sbuf_live = 2 * (a_bytes + b_bytes)
                        peak_sbuf = max(peak_sbuf, sbuf_live)

                        c_load_a = _dma_cycles(spec, a_bytes)
                        c_load_b = _dma_cycles(spec, b_bytes)
                        instructions.append(NKIInstruction(
                            opcode="DMA_LOAD",
                            engine="DMA",
                            desc=f"sbuf[A] <- hbm[%{a_node.node_id}][{m0}:{m0+m_sz}, {k0}:{k0+k_sz}]",
                            hbm_bytes=a_bytes,
                            cycles=c_load_a,
                            sbuf_live_bytes=sbuf_live,
                            psum_live_bytes=psum_bytes,
                        ))
                        instructions.append(NKIInstruction(
                            opcode="DMA_LOAD",
                            engine="DMA",
                            desc=f"sbuf[B] <- hbm[%{b_node.node_id}][{k0}:{k0+k_sz}, {n0}:{n0+n_sz}]",
                            hbm_bytes=b_bytes,
                            cycles=c_load_b,
                            sbuf_live_bytes=sbuf_live,
                            psum_live_bytes=psum_bytes,
                        ))
                        total_hbm += a_bytes + b_bytes
                        dma_cycles += c_load_a + c_load_b
                        k_tile_dma_total += c_load_a + c_load_b

                        flops = 2 * m_sz * n_sz * k_sz
                        # Systolic array latency: fill pipeline (pe_rows) + compute cycles
                        c_mm = int(math.ceil(flops / spec.tensor_flops_per_cycle)) + min(spec.pe_rows, k_sz)
                        instructions.append(NKIInstruction(
                            opcode="TENSOR_MATMUL",
                            engine="TENSOR",
                            desc=f"psum[C_{m0}_{n0}] += sbuf[A] @ sbuf[B] ({m_sz}x{k_sz}x{n_sz})",
                            flops=flops,
                            cycles=c_mm,
                            sbuf_live_bytes=sbuf_live,
                            psum_live_bytes=psum_bytes,
                        ))
                        total_flops += flops
                        tensor_cycles += c_mm
                        k_tile_compute_total += c_mm

                    # Pipelined K-loop overlaps DMA prefetch with Tensor Engine
                    pipelined_cycles += max(k_tile_dma_total, k_tile_compute_total)

                    # Fused epilogue executes directly on PSUM tile with ZERO extra HBM writeback!
                    if k.epilogue_nodes:
                        epi_dma = 0
                        for side in epilogue_side_inputs:
                            if side.shape == (N,) or side.shape == (1, N):
                                sb = n_sz * 4
                            elif side.shape == (M, 1):
                                sb = m_sz * 4
                            elif side.shape in ((1,), ()):
                                sb = 4
                            else:
                                sb = m_sz * n_sz * 4
                            c_s = _dma_cycles(spec, sb)
                            instructions.append(NKIInstruction(
                                opcode="DMA_LOAD",
                                engine="DMA",
                                desc=f"sbuf[epi_%{side.node_id}] <- hbm[%{side.node_id}] (tile)",
                                hbm_bytes=sb,
                                cycles=c_s,
                                sbuf_live_bytes=sb,
                                psum_live_bytes=psum_bytes,
                            ))
                            total_hbm += sb
                            dma_cycles += c_s
                            epi_dma += c_s

                        tile_elems = m_sz * n_sz
                        epi_flops, epi_weight = _flops_for_ew_nodes(k.epilogue_nodes, tile_elems)
                        c_vec = int(math.ceil((tile_elems * epi_weight) / spec.vector_flops_per_cycle))
                        ops_str = "->".join(e.attrs.get("fn", e.op) for e in k.epilogue_nodes)
                        instructions.append(NKIInstruction(
                            opcode="VEC_OP",
                            engine="VECTOR",
                            desc=f"psum[C_{m0}_{n0}] = fused_epilogue[{ops_str}]",
                            flops=epi_flops,
                            cycles=c_vec,
                            psum_live_bytes=psum_bytes,
                        ))
                        total_flops += epi_flops
                        vector_cycles += c_vec
                        pipelined_cycles += max(epi_dma, c_vec)

                    # Store finished tile back to HBM
                    out_bytes = m_sz * n_sz * 4
                    c_store = _dma_cycles(spec, out_bytes)
                    instructions.append(NKIInstruction(
                        opcode="DMA_STORE",
                        engine="DMA",
                        desc=f"hbm[%{out_node.node_id}][{m0}:{m0+m_sz}, {n0}:{n0+n_sz}] <- psum[C]",
                        hbm_bytes=out_bytes,
                        cycles=c_store,
                        psum_live_bytes=psum_bytes,
                    ))
                    total_hbm += out_bytes
                    dma_cycles += c_store
                    pipelined_cycles += c_store

        elif k.kind == "ELEMENTWISE":
            out_node = k.output_node
            total_elems = out_node.size
            tile_n = spec.vec_tile_elems
            ops_str = "->".join(n.attrs.get("fn", n.op) for n in k.nodes if n.op != "CONST")

            for offset in range(0, total_elems, tile_n):
                chunk = min(tile_n, total_elems - offset)
                tile_dma = 0
                sbuf_live = chunk * 4  # output tile in SBUF

                for inp in k.external_inputs:
                    if inp.size == total_elems:
                        ib = chunk * 4
                    else:
                        ib = min(inp.nbytes, chunk * 4)
                    sbuf_live += ib
                    c_ld = _dma_cycles(spec, ib)
                    instructions.append(NKIInstruction(
                        opcode="DMA_LOAD",
                        engine="DMA",
                        desc=f"sbuf[in_%{inp.node_id}] <- hbm[%{inp.node_id}][{offset}:{offset+chunk}]",
                        hbm_bytes=ib,
                        cycles=c_ld,
                        sbuf_live_bytes=sbuf_live,
                    ))
                    total_hbm += ib
                    dma_cycles += c_ld
                    tile_dma += c_ld

                peak_sbuf = max(peak_sbuf, sbuf_live)
                flops, weight = _flops_for_ew_nodes(k.nodes, chunk)
                c_vec = int(math.ceil((chunk * weight) / spec.vector_flops_per_cycle))
                instructions.append(NKIInstruction(
                    opcode="VEC_OP",
                    engine="VECTOR",
                    desc=f"sbuf[out] = fused[{ops_str}] ({chunk} elems)",
                    flops=flops,
                    cycles=c_vec,
                    sbuf_live_bytes=sbuf_live,
                ))
                total_flops += flops
                vector_cycles += c_vec

                ob = chunk * 4
                c_st = _dma_cycles(spec, ob)
                instructions.append(NKIInstruction(
                    opcode="DMA_STORE",
                    engine="DMA",
                    desc=f"hbm[%{out_node.node_id}][{offset}:{offset+chunk}] <- sbuf[out]",
                    hbm_bytes=ob,
                    cycles=c_st,
                    sbuf_live_bytes=sbuf_live,
                ))
                total_hbm += ob
                dma_cycles += c_st
                tile_dma += c_st

                # Overlap DMA with Vector Engine
                pipelined_cycles += max(tile_dma, c_vec)

        elif k.kind == "REDUCE":
            inp = k.external_inputs[0]
            out_node = k.output_node
            in_bytes = inp.nbytes
            out_bytes = out_node.nbytes
            sbuf_live = min(in_bytes, spec.vec_tile_elems * 4) + out_bytes
            peak_sbuf = max(peak_sbuf, sbuf_live)

            c_ld = _dma_cycles(spec, in_bytes)
            instructions.append(NKIInstruction(
                opcode="DMA_LOAD",
                engine="DMA",
                desc=f"sbuf[red_in] <- hbm[%{inp.node_id}] ({inp.size} elems)",
                hbm_bytes=in_bytes,
                cycles=c_ld,
                sbuf_live_bytes=sbuf_live,
            ))
            c_red = int(math.ceil(inp.size / spec.vector_flops_per_cycle))
            instructions.append(NKIInstruction(
                opcode="VEC_REDUCE",
                engine="VECTOR",
                desc=f"sbuf[red_out] = reduce_{k.reduce_op.lower()}(sbuf[red_in])",
                flops=inp.size,
                cycles=c_red,
                sbuf_live_bytes=sbuf_live,
            ))
            c_st = _dma_cycles(spec, out_bytes)
            instructions.append(NKIInstruction(
                opcode="DMA_STORE",
                engine="DMA",
                desc=f"hbm[%{out_node.node_id}] <- sbuf[red_out]",
                hbm_bytes=out_bytes,
                cycles=c_st,
                sbuf_live_bytes=sbuf_live,
            ))
            total_hbm += in_bytes + out_bytes
            total_flops += inp.size
            dma_cycles += c_ld + c_st
            vector_cycles += c_red
            pipelined_cycles += max(c_ld + c_st, c_red)

    op_counts: Dict[str, int] = {}
    for ins in instructions:
        op_counts[ins.opcode] = op_counts.get(ins.opcode, 0) + 1

    serial_cycles = dma_cycles + tensor_cycles + vector_cycles
    return TrainiumProfile(
        spec=spec,
        instructions=instructions,
        total_flops=total_flops,
        total_hbm_bytes=total_hbm,
        dma_cycles=dma_cycles,
        tensor_cycles=tensor_cycles,
        vector_cycles=vector_cycles,
        serial_cycles=serial_cycles,
        pipelined_cycles=pipelined_cycles,
        peak_sbuf_bytes=peak_sbuf,
        peak_psum_bytes=peak_psum,
        has_matmul=has_matmul,
        op_counts=op_counts,
    )


def run_trainium_simulator(
    schedule: CompiledSchedule,
    spec: Optional[NeuronCoreSpec] = None,
) -> Tuple[array.array, float, TrainiumProfile]:
    """Compile to NKI ISA, simulate cycles/roofline, and compute exact numerical output."""
    profile = lower_to_trainium(schedule, spec=spec)
    out_arr, _, _ = run_c_backend(schedule, use_neon=True, warmup=0, iters=1)
    return out_arr, profile.simulated_ms, profile
