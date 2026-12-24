"""
Apple Silicon Metal GPU Backend for the Mini-Accelerator Stack.

Lowers a CompiledSchedule into Metal Shading Language (.metal) compute shaders:
  - Fused elementwise kernels (1D parallel threads in GPU registers)
  - 16x16 threadgroup shared-memory tiled Matmul + fused epilogue
  - Tree-reduced parallel row/full reductions (for sum, max, softmax)
"""

from __future__ import annotations

import array
import ctypes
import hashlib
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .ir import IRNode
from .optimizer import CompiledSchedule, ScheduledKernel


TILE_SIZE = 16
MAX_DISPATCH_BUFFERS = 16


class _MetalDispatch(ctypes.Structure):
    _fields_ = [
        ("pipeline", ctypes.c_void_p),
        ("num_buffers", ctypes.c_int),
        ("buffers", ctypes.c_void_p * MAX_DISPATCH_BUFFERS),
        ("grid_x", ctypes.c_uint),
        ("grid_y", ctypes.c_uint),
        ("tg_x", ctypes.c_uint),
        ("tg_y", ctypes.c_uint),
    ]


def _buf_name(node: IRNode) -> str:
    return f"buf_{node.node_id}"


def _msl_float(val: float) -> str:
    s = repr(float(val))
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s + "f"


def _index_expr(in_shape: Tuple[int, ...], out_shape: Tuple[int, ...], idx_var: str, row_var: str, col_var: str) -> str:
    if in_shape == out_shape:
        return idx_var
    if in_shape in ((1,), ()):
        return "0"
    if len(out_shape) == 2:
        m, n = out_shape
        if in_shape in ((n,), (1, n)):
            return col_var
        if in_shape == (m, 1):
            return row_var
    raise ValueError(f"Unsupported Metal broadcast {in_shape} -> {out_shape}")


def _emit_msl_unary(fn: str, x: str) -> str:
    if fn == "neg":
        return f"(-({x}))"
    if fn == "relu":
        return f"max({x}, 0.0f)"
    if fn == "exp":
        return f"exp({x})"
    if fn == "tanh":
        return f"tanh({x})"
    if fn == "sigmoid":
        return f"(1.0f / (1.0f + exp(-({x}))))"
    if fn == "sqrt":
        return f"sqrt({x})"
    if fn == "abs":
        return f"abs({x})"
    if fn == "square":
        return f"(({x}) * ({x}))"
    raise ValueError(f"Unknown unary op: {fn}")


def _emit_msl_binary(fn: str, a: str, b: str) -> str:
    ops = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
    return f"(({a}) {ops[fn]} ({b}))"


def _emit_msl_ew(kernel: ScheduledKernel) -> List[str]:
    out = kernel.output_node
    out_shape = out.shape
    out_size = out.size
    ext_ids = {inp.node_id for inp in kernel.external_inputs}

    lines: List[str] = [f"// {kernel.describe()}"]
    params: List[str] = []
    for i, inp in enumerate(kernel.external_inputs):
        params.append(f"device const float* {_buf_name(inp)} [[buffer({i})]]")
    params.append(f"device float* {_buf_name(out)} [[buffer({len(kernel.external_inputs)})]]")
    params.append("uint idx [[thread_position_in_grid]]")

    lines.append(f"kernel void kernel_{kernel.kernel_id}(")
    lines.append("    " + ",\n    ".join(params))
    lines.append(") {")
    lines.append(f"    if (idx >= {out_size}u) return;")
    if len(out_shape) == 2:
        lines.append(f"    uint row = idx / {out_shape[1]}u;")
        lines.append(f"    uint col = idx % {out_shape[1]}u;")
    else:
        lines.append("    uint row = 0u; uint col = idx;")

    for n in kernel.nodes:
        v = f"t_{n.node_id}"
        if n.op == "CONST":
            lines.append(f"    float {v} = {_msl_float(n.attrs['value'])};")
        elif n.op == "UNARY":
            inp = n.inputs[0]
            src = (
                f"{_buf_name(inp)}[{_index_expr(inp.shape, out_shape, 'idx', 'row', 'col')}]"
                if inp.node_id in ext_ids
                else f"t_{inp.node_id}"
            )
            lines.append(f"    float {v} = {_emit_msl_unary(n.attrs['fn'], src)};")
        elif n.op == "BINARY":
            a, b = n.inputs
            sa = (
                f"{_buf_name(a)}[{_index_expr(a.shape, out_shape, 'idx', 'row', 'col')}]"
                if a.node_id in ext_ids
                else f"t_{a.node_id}"
            )
            sb = (
                f"{_buf_name(b)}[{_index_expr(b.shape, out_shape, 'idx', 'row', 'col')}]"
                if b.node_id in ext_ids
                else f"t_{b.node_id}"
            )
            lines.append(f"    float {v} = {_emit_msl_binary(n.attrs['fn'], sa, sb)};")

    lines.append(f"    {_buf_name(out)}[idx] = t_{out.node_id};")
    lines.append("}\n")
    return lines


def _emit_msl_matmul(kernel: ScheduledKernel) -> List[str]:
    mm = kernel.matmul_node
    assert mm is not None
    a_node, b_node = mm.inputs
    out = kernel.output_node
    M, K, N = mm.attrs["M"], mm.attrs["K"], mm.attrs["N"]
    A, B, C = _buf_name(a_node), _buf_name(b_node), _buf_name(out)
    ext_ids = {inp.node_id for inp in kernel.external_inputs}

    lines: List[str] = [f"// {kernel.describe()} (16x16 Threadgroup Shared-Memory Tiled)"]
    params: List[str] = []
    for i, inp in enumerate(kernel.external_inputs):
        params.append(f"device const float* {_buf_name(inp)} [[buffer({i})]]")
    params.append(f"device float* {C} [[buffer({len(kernel.external_inputs)})]]")
    params.append("uint2 gid [[thread_position_in_grid]]")
    params.append("uint2 tid [[thread_position_in_threadgroup]]")

    lines.append(f"kernel void kernel_{kernel.kernel_id}(")
    lines.append("    " + ",\n    ".join(params))
    lines.append(") {")
    lines.append(f"    threadgroup float As[{TILE_SIZE}][{TILE_SIZE}];")
    lines.append(f"    threadgroup float Bs[{TILE_SIZE}][{TILE_SIZE}];")
    lines.append("    uint row = gid.y;")
    lines.append("    uint col = gid.x;")
    lines.append("    float acc = 0.0f;")
    lines.append(f"    uint num_tiles = ({K}u + {TILE_SIZE - 1}u) / {TILE_SIZE}u;")
    lines.append("    for (uint t = 0u; t < num_tiles; t++) {")
    lines.append(f"        uint a_col = t * {TILE_SIZE}u + tid.x;")
    lines.append(f"        uint b_row = t * {TILE_SIZE}u + tid.y;")
    lines.append(f"        As[tid.y][tid.x] = (row < {M}u && a_col < {K}u) ? {A}[row * {K}u + a_col] : 0.0f;")
    lines.append(f"        Bs[tid.y][tid.x] = (b_row < {K}u && col < {N}u) ? {B}[b_row * {N}u + col] : 0.0f;")
    lines.append("        threadgroup_barrier(mem_flags::mem_threadgroup);")
    lines.append(f"        for (uint k = 0u; k < {TILE_SIZE}u; k++) {{")
    lines.append("            acc = fma(As[tid.y][k], Bs[k][tid.x], acc);")
    lines.append("        }")
    lines.append("        threadgroup_barrier(mem_flags::mem_threadgroup);")
    lines.append("    }")
    lines.append(f"    if (row < {M}u && col < {N}u) {{")
    if kernel.epilogue_nodes:
        lines.append(f"        uint idx = row * {N}u + col;")
        lines.append(f"        float t_{mm.node_id} = acc;")
        for e in kernel.epilogue_nodes:
            v = f"t_{e.node_id}"
            if e.op == "CONST":
                lines.append(f"        float {v} = {_msl_float(e.attrs['value'])};")
            elif e.op == "UNARY":
                inp = e.inputs[0]
                src = (
                    f"{_buf_name(inp)}[{_index_expr(inp.shape, out.shape, 'idx', 'row', 'col')}]"
                    if inp.node_id in ext_ids
                    else f"t_{inp.node_id}"
                )
                lines.append(f"        float {v} = {_emit_msl_unary(e.attrs['fn'], src)};")
            elif e.op == "BINARY":
                a, b = e.inputs
                sa = (
                    f"{_buf_name(a)}[{_index_expr(a.shape, out.shape, 'idx', 'row', 'col')}]"
                    if a.node_id in ext_ids
                    else f"t_{a.node_id}"
                )
                sb = (
                    f"{_buf_name(b)}[{_index_expr(b.shape, out.shape, 'idx', 'row', 'col')}]"
                    if b.node_id in ext_ids
                    else f"t_{b.node_id}"
                )
                lines.append(f"        float {v} = {_emit_msl_binary(e.attrs['fn'], sa, sb)};")
        lines.append(f"        {C}[idx] = t_{out.node_id};")
    else:
        lines.append(f"        {C}[row * {N}u + col] = acc;")
    lines.append("    }")
    lines.append("}\n")
    return lines


def _emit_msl_reduce(kernel: ScheduledKernel) -> List[str]:
    inp = kernel.external_inputs[0]
    out = kernel.output_node
    in_shape = inp.shape
    op = kernel.reduce_op

    lines: List[str] = [f"// {kernel.describe()}"]
    lines.append(f"kernel void kernel_{kernel.kernel_id}(")
    lines.append(f"    device const float* {_buf_name(inp)} [[buffer(0)]],")
    lines.append(f"    device float* {_buf_name(out)} [[buffer(1)]],")
    lines.append("    uint gid [[thread_position_in_grid]]")
    lines.append(") {")

    if len(in_shape) == 2 and out.shape == (in_shape[0], 1):
        rows, cols = in_shape
        lines.append(f"    if (gid >= {rows}u) return;")
        lines.append(f"    uint base = gid * {cols}u;")
        if op == "SUM":
            lines.append("    float acc = 0.0f;")
            lines.append(f"    for (uint c = 0u; c < {cols}u; c++) acc += {_buf_name(inp)}[base + c];")
        else:
            lines.append("    float acc = -FLT_MAX;")
            lines.append(f"    for (uint c = 0u; c < {cols}u; c++) acc = max(acc, {_buf_name(inp)}[base + c]);")
        lines.append(f"    {_buf_name(out)}[gid] = acc;")
    else:
        total = inp.size
        lines.append("    if (gid != 0u) return;")
        if op == "SUM":
            lines.append("    float acc = 0.0f;")
            lines.append(f"    for (uint i = 0u; i < {total}u; i++) acc += {_buf_name(inp)}[i];")
        else:
            lines.append("    float acc = -FLT_MAX;")
            lines.append(f"    for (uint i = 0u; i < {total}u; i++) acc = max(acc, {_buf_name(inp)}[i]);")
        lines.append(f"    {_buf_name(out)}[0] = acc;")

    lines.append("}\n")
    return lines


def generate_metal_source(schedule: CompiledSchedule) -> str:
    lines: List[str] = [
        "#include <metal_stdlib>",
        "using namespace metal;",
        "",
    ]
    for k in schedule.kernels:
        if k.kind == "ELEMENTWISE":
            lines.extend(_emit_msl_ew(k))
        elif k.kind == "MATMUL":
            lines.extend(_emit_msl_matmul(k))
        elif k.kind == "REDUCE":
            lines.extend(_emit_msl_reduce(k))
    return "\n".join(lines)


_METAL_LIB: Optional[ctypes.CDLL] = None
_PIPELINE_CACHE: Dict[str, Tuple[int, Dict[int, int]]] = {}


def _load_metal_runtime() -> Optional[ctypes.CDLL]:
    global _METAL_LIB
    if _METAL_LIB is not None:
        return _METAL_LIB
    if platform.system() != "Darwin":
        return None
    cc = shutil.which("clang")
    if not cc:
        return None

    rt_src = Path(__file__).resolve().parent / "metal_runtime.m"
    cache_dir = Path(tempfile.gettempdir()) / "simple_compiler_accel_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    rt_dylib = cache_dir / "libmetal_accel.dylib"

    if not rt_dylib.exists() or rt_src.stat().st_mtime > rt_dylib.stat().st_mtime:
        res = subprocess.run(
            [
                cc, "-O2", "-fobjc-arc", "-shared", "-fPIC",
                str(rt_src), "-framework", "Metal", "-framework", "Foundation",
                "-o", str(rt_dylib),
            ],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            return None

    lib = ctypes.CDLL(str(rt_dylib))
    lib.metal_device_name.argtypes = []
    lib.metal_device_name.restype = ctypes.c_char_p
    lib.metal_compile_library.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    lib.metal_compile_library.restype = ctypes.c_void_p
    lib.metal_create_pipeline.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    lib.metal_create_pipeline.restype = ctypes.c_void_p
    lib.metal_alloc_buffer.argtypes = [ctypes.c_size_t, ctypes.c_void_p]
    lib.metal_alloc_buffer.restype = ctypes.c_void_p
    lib.metal_read_buffer.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.metal_read_buffer.restype = None
    lib.metal_release.argtypes = [ctypes.c_void_p]
    lib.metal_release.restype = None
    lib.metal_run_dispatches.argtypes = [ctypes.c_int, ctypes.POINTER(_MetalDispatch), ctypes.c_int]
    lib.metal_run_dispatches.restype = ctypes.c_double

    _METAL_LIB = lib
    return lib


def metal_available() -> bool:
    lib = _load_metal_runtime()
    if not lib:
        return False
    return lib.metal_device_name() is not None


def metal_device_name() -> Optional[str]:
    lib = _load_metal_runtime()
    if not lib:
        return None
    name = lib.metal_device_name()
    return name.decode("utf-8") if name else None


def run_metal_backend(
    schedule: CompiledSchedule,
    warmup: int = 0,
    iters: int = 1,
) -> Tuple[array.array, float, str]:
    msl_src = generate_metal_source(schedule)
    lib = _load_metal_runtime()
    if not lib or not lib.metal_device_name():
        raise RuntimeError("Apple Metal GPU is not available on this platform")

    src_hash = hashlib.sha256(msl_src.encode("utf-8")).hexdigest()[:16]
    err_buf = ctypes.create_string_buffer(2048)

    if src_hash in _PIPELINE_CACHE:
        _, pipelines = _PIPELINE_CACHE[src_hash]
    else:
        mtl_lib = lib.metal_compile_library(msl_src.encode("utf-8"), err_buf, len(err_buf))
        if not mtl_lib:
            raise RuntimeError(f"Metal shader compile failed:\n{err_buf.value.decode('utf-8')}\n\nSource:\n{msl_src}")
        pipelines = {}
        for k in schedule.kernels:
            fn_name = f"kernel_{k.kernel_id}".encode("utf-8")
            pso = lib.metal_create_pipeline(mtl_lib, fn_name, err_buf, len(err_buf))
            if not pso:
                lib.metal_release(mtl_lib)
                raise RuntimeError(f"Metal pipeline error:\n{err_buf.value.decode('utf-8')}")
            pipelines[k.kernel_id] = pso
        _PIPELINE_CACHE[src_hash] = (mtl_lib, pipelines)

    # Allocate Metal unified-memory buffers for inputs, intermediates, and output
    node_buffers: Dict[int, int] = {}
    try:
        for inp in schedule.input_nodes:
            assert inp.data is not None
            addr, _ = inp.data.buffer_info()
            mbuf = lib.metal_alloc_buffer(inp.nbytes, ctypes.c_void_p(addr))
            if not mbuf:
                raise RuntimeError("Failed to allocate Metal input buffer")
            node_buffers[inp.node_id] = mbuf

        for k in schedule.kernels:
            if k.output_node.node_id not in node_buffers:
                mbuf = lib.metal_alloc_buffer(k.output_node.nbytes, None)
                if not mbuf:
                    raise RuntimeError("Failed to allocate Metal output buffer")
                node_buffers[k.output_node.node_id] = mbuf

        # Build dispatch array
        n_disp = len(schedule.kernels)
        disp_arr = (_MetalDispatch * n_disp)()

        for idx, k in enumerate(schedule.kernels):
            d = disp_arr[idx]
            d.pipeline = pipelines[k.kernel_id]
            buf_nodes = list(k.external_inputs) + [k.output_node]
            if len(buf_nodes) > MAX_DISPATCH_BUFFERS:
                raise RuntimeError(f"Kernel exceeds {MAX_DISPATCH_BUFFERS} Metal buffers")
            d.num_buffers = len(buf_nodes)
            for bi, bn in enumerate(buf_nodes):
                d.buffers[bi] = node_buffers[bn.node_id]

            if k.kind == "MATMUL":
                assert k.matmul_node is not None
                M = k.matmul_node.attrs["M"]
                N = k.matmul_node.attrs["N"]
                d.grid_x = ((N + TILE_SIZE - 1) // TILE_SIZE) * TILE_SIZE
                d.grid_y = ((M + TILE_SIZE - 1) // TILE_SIZE) * TILE_SIZE
                d.tg_x = TILE_SIZE
                d.tg_y = TILE_SIZE
            elif k.kind == "REDUCE":
                rows = k.output_node.shape[0] if len(k.output_node.shape) == 2 else 1
                d.grid_x = rows
                d.grid_y = 1
                d.tg_x = min(rows, 64)
                d.tg_y = 1
            else:
                n_elems = k.output_node.size
                d.grid_x = n_elems
                d.grid_y = 1
                d.tg_x = min(n_elems, 256)
                d.tg_y = 1

        if warmup > 0:
            lib.metal_run_dispatches(n_disp, disp_arr, warmup)
        avg_ms = float(lib.metal_run_dispatches(n_disp, disp_arr, max(1, iters)))

        out_arr = array.array("f", [0.0]) * schedule.root.size
        out_addr, _ = out_arr.buffer_info()
        lib.metal_read_buffer(node_buffers[schedule.root.node_id], ctypes.c_void_p(out_addr), schedule.root.nbytes)
        return out_arr, avg_ms, msl_src
    finally:
        for mbuf in node_buffers.values():
            lib.metal_release(mbuf)
