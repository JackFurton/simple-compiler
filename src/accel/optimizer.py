"""
Tensor IR Optimizer & Kernel Scheduler (Operator Fusion + Matmul Epilogue Fusion).

Takes a lazy IRNode DAG and produces a CompiledSchedule of fused Kernels:
  - Elementwise chains (e.g. relu(a * b + c)) fuse into a single FusedElementwise
    kernel, eliminating intermediate DRAM/HBM reads and writes.
  - Elementwise epilogues after MATMUL (e.g. relu(A @ B + bias)) fuse directly
    into the Matmul kernel's register/PSUM writeback!
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from .ir import IRNode, numel, topo_sort


ELEMENTWISE_OPS = {"UNARY", "BINARY", "CONST"}


@dataclass
class ScheduledKernel:
    kernel_id: int
    kind: str  # "ELEMENTWISE", "MATMUL", "REDUCE"
    output_node: IRNode
    nodes: List[IRNode]  # Internal nodes fused inside this kernel (in topo order)
    external_inputs: List[IRNode]  # Materialized buffer nodes read by this kernel
    matmul_node: Optional[IRNode] = None  # For MATMUL (+ optional fused epilogue)
    epilogue_nodes: List[IRNode] = field(default_factory=list)
    reduce_op: str = ""  # "SUM" or "MAX" for REDUCE

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.output_node.shape

    @property
    def size(self) -> int:
        return self.output_node.size

    def describe(self) -> str:
        ins = ", ".join(f"%{n.node_id}{list(n.shape)}" for n in self.external_inputs)
        if self.kind == "MATMUL":
            assert self.matmul_node is not None
            m = self.matmul_node.attrs["M"]
            k = self.matmul_node.attrs["K"]
            n = self.matmul_node.attrs["N"]
            epi = ""
            if self.epilogue_nodes:
                ops = " -> ".join(e.attrs.get("fn", e.op) for e in self.epilogue_nodes)
                epi = f" + fused_epilogue[{ops}]"
            return f"Kernel#{self.kernel_id} MATMUL[{m}x{k}x{n}]{epi} ({ins}) -> %{self.output_node.node_id}"
        if self.kind == "REDUCE":
            return f"Kernel#{self.kernel_id} REDUCE_{self.reduce_op} ({ins}) -> %{self.output_node.node_id}{list(self.shape)}"
        ops = " -> ".join(n.attrs.get("fn", n.op) for n in self.nodes if n.op != "CONST")
        return f"Kernel#{self.kernel_id} FUSED_EW[{ops}] ({ins}) -> %{self.output_node.node_id}{list(self.shape)}"


@dataclass
class ScheduleStats:
    raw_compute_ops: int
    fused_kernels: int
    unfused_intermediate_bytes: int
    fused_intermediate_bytes: int

    @property
    def eliminated_bytes(self) -> int:
        return max(0, self.unfused_intermediate_bytes - self.fused_intermediate_bytes)


@dataclass
class CompiledSchedule:
    root: IRNode
    input_nodes: List[IRNode]
    kernels: List[ScheduledKernel]
    materialized_nodes: Set[int]
    stats: ScheduleStats

    def summary(self) -> str:
        lines = [
            f"CompiledSchedule ({self.stats.raw_compute_ops} ops -> {self.stats.fused_kernels} kernels, "
            f"eliminated {self.stats.eliminated_bytes:,} intermediate bytes):"
        ]
        for k in self.kernels:
            lines.append(f"  {k.describe()}")
        return "\n".join(lines)


def _count_consumers(nodes: List[IRNode]) -> Dict[int, int]:
    counts: Dict[int, int] = {n.node_id: 0 for n in nodes}
    for n in nodes:
        for inp in n.inputs:
            counts[inp.node_id] = counts.get(inp.node_id, 0) + 1
    return counts


def _is_same_element_shape(a: IRNode, b: IRNode) -> bool:
    return a.shape == b.shape


def compile_schedule(root: IRNode, fuse: bool = True) -> CompiledSchedule:
    """Lower a lazy IRNode DAG into a ScheduledKernel list with optional fusion."""
    nodes = topo_sort(root)
    consumers = _count_consumers(nodes)
    input_nodes = [n for n in nodes if n.op == "INPUT"]
    compute_nodes = [n for n in nodes if n.op not in ("INPUT", "CONST")]

    unfused_inter_bytes = sum(n.nbytes for n in compute_nodes if n.node_id != root.node_id)

    # Decide which nodes must be materialized into their own memory buffers.
    # Always materialize: INPUTs, root output, REDUCE outputs, and multi-consumer non-const nodes.
    materialized: Set[int] = {n.node_id for n in input_nodes}
    materialized.add(root.node_id)

    if not fuse:
        # Unfused mode: every compute node becomes its own kernel
        for n in compute_nodes:
            materialized.add(n.node_id)
    else:
        for n in compute_nodes:
            if n.op in ("REDUCE_SUM", "REDUCE_MAX"):
                materialized.add(n.node_id)
            elif consumers.get(n.node_id, 0) > 1:
                materialized.add(n.node_id)
            elif n.op == "MATMUL":
                # Keep MATMUL fused ONLY if its sole consumer is a same-shape elementwise op
                # (we check downstream in the matmul epilogue pass below)
                pass

    # Map each node to its consumer list for matmul epilogue fusion
    consumer_nodes: Dict[int, List[IRNode]] = {n.node_id: [] for n in nodes}
    for n in nodes:
        for inp in n.inputs:
            consumer_nodes[inp.node_id].append(n)

    # Identify matmul + single-chain elementwise epilogue fusions
    matmul_epilogue_map: Dict[int, Tuple[IRNode, List[IRNode]]] = {}
    absorbed_into_matmul: Set[int] = set()

    if fuse:
        for n in compute_nodes:
            if n.op != "MATMUL":
                continue
            if n.node_id == root.node_id or consumers.get(n.node_id, 0) != 1:
                materialized.add(n.node_id)
                continue

            # Walk forward along single-consumer same-shape elementwise chain
            epilogue: List[IRNode] = []
            curr = n
            while True:
                c_list = consumer_nodes.get(curr.node_id, [])
                if len(c_list) != 1:
                    break
                nxt = c_list[0]
                if nxt.op not in ("UNARY", "BINARY"):
                    break
                if nxt.shape != n.shape:
                    break
                # Ensure any OTHER input of nxt is either CONST or already materialized/earlier (not depending on n)
                other_ok = True
                for inp in nxt.inputs:
                    if inp.node_id != curr.node_id:
                        if inp.op not in ("INPUT", "CONST") and inp.node_id not in materialized:
                            # Materialize that side input so matmul epilogue can read it directly
                            materialized.add(inp.node_id)
                if not other_ok:
                    break
                epilogue.append(nxt)
                absorbed_into_matmul.add(nxt.node_id)
                curr = nxt
                if curr.node_id == root.node_id or consumers.get(curr.node_id, 0) != 1:
                    break

            if epilogue:
                final_node = epilogue[-1]
                materialized.add(final_node.node_id)
                absorbed_into_matmul.add(n.node_id)
                matmul_epilogue_map[final_node.node_id] = (n, epilogue)
            else:
                materialized.add(n.node_id)

    # Also ensure inputs to REDUCE or MATMUL are materialized
    for n in compute_nodes:
        if n.op in ("MATMUL", "REDUCE_SUM", "REDUCE_MAX"):
            for inp in n.inputs:
                if inp.op != "CONST":
                    materialized.add(inp.node_id)

    # Build ScheduledKernels in topological order for each materialized compute node
    kernels: List[ScheduledKernel] = []
    kernel_counter = 0

    for n in compute_nodes:
        if n.node_id not in materialized:
            continue

        kernel_counter += 1

        # Case 1: Fused Matmul + Epilogue
        if n.node_id in matmul_epilogue_map:
            mm_node, epi_nodes = matmul_epilogue_map[n.node_id]
            ext_inputs: List[IRNode] = []
            seen_ext: Set[int] = set()
            for inp in mm_node.inputs:
                if inp.node_id not in seen_ext:
                    seen_ext.add(inp.node_id)
                    ext_inputs.append(inp)
            internal_ids = {mm_node.node_id} | {e.node_id for e in epi_nodes}
            for e in epi_nodes:
                for inp in e.inputs:
                    if inp.node_id not in internal_ids and inp.op != "CONST" and inp.node_id not in seen_ext:
                        seen_ext.add(inp.node_id)
                        ext_inputs.append(inp)
            kernels.append(ScheduledKernel(
                kernel_id=kernel_counter,
                kind="MATMUL",
                output_node=n,
                nodes=[mm_node] + epi_nodes,
                external_inputs=ext_inputs,
                matmul_node=mm_node,
                epilogue_nodes=epi_nodes,
            ))
            continue

        # Case 2: Standalone Matmul
        if n.op == "MATMUL":
            kernels.append(ScheduledKernel(
                kernel_id=kernel_counter,
                kind="MATMUL",
                output_node=n,
                nodes=[n],
                external_inputs=list(n.inputs),
                matmul_node=n,
                epilogue_nodes=[],
            ))
            continue

        # Case 3: Reduction
        if n.op in ("REDUCE_SUM", "REDUCE_MAX"):
            kernels.append(ScheduledKernel(
                kernel_id=kernel_counter,
                kind="REDUCE",
                output_node=n,
                nodes=[n],
                external_inputs=list(n.inputs),
                reduce_op="SUM" if n.op == "REDUCE_SUM" else "MAX",
            ))
            continue

        # Case 4: Elementwise (collect fused upstream non-materialized elementwise subgraph)
        internal_nodes: List[IRNode] = []
        ext_inputs = []
        seen_internal: Set[int] = set()
        seen_ext = set()

        def collect_ew(cur: IRNode, is_root: bool = False) -> None:
            if not is_root and cur.node_id in materialized:
                if cur.node_id not in seen_ext:
                    seen_ext.add(cur.node_id)
                    ext_inputs.append(cur)
                return
            if cur.node_id in seen_internal:
                return
            seen_internal.add(cur.node_id)
            for inp in cur.inputs:
                collect_ew(inp, is_root=False)
            internal_nodes.append(cur)

        collect_ew(n, is_root=True)
        kernels.append(ScheduledKernel(
            kernel_id=kernel_counter,
            kind="ELEMENTWISE",
            output_node=n,
            nodes=internal_nodes,
            external_inputs=ext_inputs,
        ))

    fused_inter_bytes = sum(
        k.output_node.nbytes for k in kernels if k.output_node.node_id != root.node_id
    )

    stats = ScheduleStats(
        raw_compute_ops=len(compute_nodes),
        fused_kernels=len(kernels),
        unfused_intermediate_bytes=unfused_inter_bytes,
        fused_intermediate_bytes=fused_inter_bytes,
    )

    return CompiledSchedule(
        root=root,
        input_nodes=input_nodes,
        kernels=kernels,
        materialized_nodes=materialized,
        stats=stats,
    )
