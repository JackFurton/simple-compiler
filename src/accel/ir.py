"""
Lazy Tensor IR & Computation Graph Frontend (inspired by tinygrad & NKI).

Operations on Tensor objects build an immutable computation DAG instead of
executing eagerly. The optimizer (src/accel/optimizer.py) then fuses elementwise
chains and matmul epilogues before lowering to Scalar C, ARM NEON SIMD,
Apple Metal GPU, or the Mini-Trainium SRAM/DMA Simulator.
"""

from __future__ import annotations

import array
import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


def numel(shape: Tuple[int, ...]) -> int:
    total = 1
    for dim in shape:
        total *= dim
    return total


def broadcast_shapes(a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[int, ...]:
    """Compute NumPy/PyTorch-style broadcasted shape for 1D/2D/scalar tensors."""
    if a == b:
        return a
    if a == (1,) or a == ():
        return b
    if b == (1,) or b == ():
        return a
    # Support 2D [M, N] with 1D [N], [1, N], or [M, 1]
    ndim = max(len(a), len(b))
    pa = (1,) * (ndim - len(a)) + a
    pb = (1,) * (ndim - len(b)) + b
    out: List[int] = []
    for da, db in zip(pa, pb):
        if da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            raise ValueError(f"Incompatible shapes for broadcast: {a} and {b}")
    return tuple(out)


@dataclass
class IRNode:
    node_id: int
    op: str  # INPUT, CONST, UNARY, BINARY, MATMUL, REDUCE_SUM, REDUCE_MAX
    shape: Tuple[int, ...]
    inputs: Tuple["IRNode", ...] = ()
    attrs: Dict[str, Any] = field(default_factory=dict)
    data: Optional[array.array] = None  # float32 buffer for INPUT nodes
    name: str = ""

    @property
    def size(self) -> int:
        return numel(self.shape)

    @property
    def nbytes(self) -> int:
        return self.size * 4  # float32

    def __hash__(self) -> int:
        return hash(self.node_id)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, IRNode) and self.node_id == other.node_id

    def short_repr(self) -> str:
        op_detail = self.attrs.get("fn", self.op)
        in_ids = ", ".join(f"%{n.node_id}" for n in self.inputs)
        if self.op == "INPUT":
            label = f" {self.name}" if self.name else ""
            return f"%{self.node_id} = INPUT{label} : f32{list(self.shape)}"
        if self.op == "CONST":
            return f"%{self.node_id} = CONST({self.attrs['value']}) : f32{list(self.shape)}"
        return f"%{self.node_id} = {self.op}.{op_detail}({in_ids}) : f32{list(self.shape)}"


_NODE_COUNTER = 0


def _next_node_id() -> int:
    global _NODE_COUNTER
    _NODE_COUNTER += 1
    return _NODE_COUNTER


def topo_sort(root: IRNode) -> List[IRNode]:
    visited = set()
    order: List[IRNode] = []

    def dfs(n: IRNode) -> None:
        if n.node_id in visited:
            return
        visited.add(n.node_id)
        for inp in n.inputs:
            dfs(inp)
        order.append(n)

    dfs(root)
    return order


def format_graph(root: IRNode) -> str:
    nodes = topo_sort(root)
    lines = [f"TensorIR Graph ({len(nodes)} nodes, output=%{root.node_id} f32{list(root.shape)}):"]
    for n in nodes:
        lines.append(f"  {n.short_repr()}")
    return "\n".join(lines)


class Tensor:
    """Lazy float32 tensor backed by an IRNode DAG."""

    def __init__(self, node: IRNode):
        self.node = node

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.node.shape

    @property
    def size(self) -> int:
        return self.node.size

    @property
    def nbytes(self) -> int:
        return self.node.nbytes

    # --- Constructors ---
    @classmethod
    def from_buffer(cls, buf: array.array, shape: Tuple[int, ...], name: str = "") -> "Tensor":
        if buf.typecode != "f":
            buf = array.array("f", buf)
        if len(buf) != numel(shape):
            raise ValueError(f"Buffer length {len(buf)} does not match shape {shape}")
        node = IRNode(
            node_id=_next_node_id(),
            op="INPUT",
            shape=tuple(shape),
            data=buf,
            name=name,
        )
        return cls(node)

    @classmethod
    def from_list(cls, data: Sequence[Any], shape: Optional[Tuple[int, ...]] = None, name: str = "") -> "Tensor":
        flat: List[float] = []

        def _flatten(obj: Any, dims: List[int], depth: int) -> None:
            if isinstance(obj, (list, tuple)):
                if len(dims) == depth:
                    dims.append(len(obj))
                for item in obj:
                    _flatten(item, dims, depth + 1)
            else:
                flat.append(float(obj))

        inferred: List[int] = []
        _flatten(data, inferred, 0)
        final_shape = tuple(shape) if shape is not None else tuple(inferred or [len(flat)])
        return cls.from_buffer(array.array("f", flat), final_shape, name=name)

    @classmethod
    def zeros(cls, shape: Tuple[int, ...], name: str = "") -> "Tensor":
        return cls.from_buffer(array.array("f", [0.0]) * numel(shape), shape, name=name)

    @classmethod
    def ones(cls, shape: Tuple[int, ...], name: str = "") -> "Tensor":
        return cls.from_buffer(array.array("f", [1.0]) * numel(shape), shape, name=name)

    @classmethod
    def full(cls, shape: Tuple[int, ...], value: float, name: str = "") -> "Tensor":
        return cls.from_buffer(array.array("f", [float(value)]) * numel(shape), shape, name=name)

    @classmethod
    def arange(cls, n: int, start: float = 0.0, step: float = 1.0, name: str = "") -> "Tensor":
        buf = array.array("f", (start + i * step for i in range(n)))
        return cls.from_buffer(buf, (n,), name=name)

    @classmethod
    def randn(cls, shape: Tuple[int, ...], seed: int = 42, scale: float = 1.0, name: str = "") -> "Tensor":
        # Fast deterministic LCG-based Box-Muller or uniform-approx so 1M floats init fast in pure Python
        n = numel(shape)
        rng = random.Random(seed)
        if n <= 65536:
            buf = array.array("f", (rng.gauss(0.0, scale) for _ in range(n)))
        else:
            # Generate a 4096-value Gaussian tile and permute-stride it for instant multi-MB test buffers
            tile_n = 4096
            tile = [rng.gauss(0.0, scale) for _ in range(tile_n)]
            buf = array.array("f", tile) * (n // tile_n)
            rem = n % tile_n
            if rem:
                buf.extend(tile[:rem])
        return cls.from_buffer(buf, shape, name=name)

    @classmethod
    def const(cls, value: float, shape: Tuple[int, ...] = (1,)) -> "Tensor":
        node = IRNode(
            node_id=_next_node_id(),
            op="CONST",
            shape=tuple(shape),
            attrs={"value": float(value)},
        )
        return cls(node)

    def _as_tensor(self, other: Union["Tensor", int, float]) -> "Tensor":
        if isinstance(other, Tensor):
            return other
        return Tensor.const(float(other), shape=(1,))

    # --- Unary Elementwise Ops ---
    def _unary(self, fn: str) -> "Tensor":
        node = IRNode(
            node_id=_next_node_id(),
            op="UNARY",
            shape=self.shape,
            inputs=(self.node,),
            attrs={"fn": fn},
        )
        return Tensor(node)

    def __neg__(self) -> "Tensor":
        return self._unary("neg")

    def relu(self) -> "Tensor":
        return self._unary("relu")

    def exp(self) -> "Tensor":
        return self._unary("exp")

    def tanh(self) -> "Tensor":
        return self._unary("tanh")

    def sigmoid(self) -> "Tensor":
        return self._unary("sigmoid")

    def sqrt(self) -> "Tensor":
        return self._unary("sqrt")

    def abs(self) -> "Tensor":
        return self._unary("abs")

    def square(self) -> "Tensor":
        return self._unary("square")

    # --- Binary Elementwise Ops ---
    def _binary(self, fn: str, other: Union["Tensor", int, float]) -> "Tensor":
        rhs = self._as_tensor(other)
        out_shape = broadcast_shapes(self.shape, rhs.shape)
        node = IRNode(
            node_id=_next_node_id(),
            op="BINARY",
            shape=out_shape,
            inputs=(self.node, rhs.node),
            attrs={"fn": fn},
        )
        return Tensor(node)

    def __add__(self, other: Union["Tensor", int, float]) -> "Tensor":
        return self._binary("add", other)

    def __radd__(self, other: Union["Tensor", int, float]) -> "Tensor":
        return self._as_tensor(other)._binary("add", self)

    def __sub__(self, other: Union["Tensor", int, float]) -> "Tensor":
        return self._binary("sub", other)

    def __rsub__(self, other: Union["Tensor", int, float]) -> "Tensor":
        return self._as_tensor(other)._binary("sub", self)

    def __mul__(self, other: Union["Tensor", int, float]) -> "Tensor":
        return self._binary("mul", other)

    def __rmul__(self, other: Union["Tensor", int, float]) -> "Tensor":
        return self._as_tensor(other)._binary("mul", self)

    def __truediv__(self, other: Union["Tensor", int, float]) -> "Tensor":
        return self._binary("div", other)

    def __rtruediv__(self, other: Union["Tensor", int, float]) -> "Tensor":
        return self._as_tensor(other)._binary("div", self)

    # --- Matrix Multiplication ---
    def matmul(self, other: "Tensor") -> "Tensor":
        if len(self.shape) != 2 or len(other.shape) != 2:
            raise ValueError(f"matmul requires 2D tensors, got {self.shape} and {other.shape}")
        m, k1 = self.shape
        k2, n = other.shape
        if k1 != k2:
            raise ValueError(f"matmul inner dimensions mismatch: {self.shape} @ {other.shape}")
        node = IRNode(
            node_id=_next_node_id(),
            op="MATMUL",
            shape=(m, n),
            inputs=(self.node, other.node),
            attrs={"M": m, "K": k1, "N": n},
        )
        return Tensor(node)

    def __matmul__(self, other: "Tensor") -> "Tensor":
        return self.matmul(other)

    # --- Row-wise / Full Reductions ---
    def sum(self, axis: Optional[int] = None) -> "Tensor":
        if axis is None:
            out_shape = (1,)
            reduce_axis = -1 if len(self.shape) == 1 else None
        elif axis in (-1, len(self.shape) - 1):
            if len(self.shape) == 1:
                out_shape = (1,)
            elif len(self.shape) == 2:
                out_shape = (self.shape[0], 1)
            else:
                raise ValueError("Only 1D and 2D reductions are supported")
            reduce_axis = len(self.shape) - 1
        else:
            raise ValueError(f"Unsupported reduction axis {axis} for shape {self.shape}")
        node = IRNode(
            node_id=_next_node_id(),
            op="REDUCE_SUM",
            shape=out_shape,
            inputs=(self.node,),
            attrs={"axis": reduce_axis, "in_shape": self.shape},
        )
        return Tensor(node)

    def max(self, axis: Optional[int] = None) -> "Tensor":
        if axis is None:
            out_shape = (1,)
            reduce_axis = -1 if len(self.shape) == 1 else None
        elif axis in (-1, len(self.shape) - 1):
            if len(self.shape) == 1:
                out_shape = (1,)
            elif len(self.shape) == 2:
                out_shape = (self.shape[0], 1)
            else:
                raise ValueError("Only 1D and 2D reductions are supported")
            reduce_axis = len(self.shape) - 1
        else:
            raise ValueError(f"Unsupported reduction axis {axis} for shape {self.shape}")
        node = IRNode(
            node_id=_next_node_id(),
            op="REDUCE_MAX",
            shape=out_shape,
            inputs=(self.node,),
            attrs={"axis": reduce_axis, "in_shape": self.shape},
        )
        return Tensor(node)

    # --- High-level Composed ML Ops ---
    def softmax(self) -> "Tensor":
        """Numerically stable row-wise softmax built purely from lazy primitives."""
        m = self.max(axis=-1)
        shifted = self - m
        exps = shifted.exp()
        denom = exps.sum(axis=-1)
        return exps / denom

    # --- Inspection & Execution Helpers ---
    def graph_str(self) -> str:
        return format_graph(self.node)

    def realize(self, backend: str = "c_neon", fuse: bool = True) -> "ExecutionResult":
        from .runner import execute
        return execute(self, backend=backend, fuse=fuse)

    def __repr__(self) -> str:
        return f"Tensor(id=%{self.node.node_id}, op={self.node.op}, shape={self.shape})"
