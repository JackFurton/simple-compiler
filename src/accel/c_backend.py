"""
Scalar C and ARM NEON SIMD C Backends for the Mini-Accelerator Stack.

Generates standalone C code from a CompiledSchedule, compiles it to a shared
library (.dylib / .so), and executes it in-process via ctypes with exact
CLOCK_MONOTONIC kernel timing.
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

from .ir import IRNode, numel
from .optimizer import CompiledSchedule, ScheduledKernel


NEON_SUPPORTED_UNARY = {"neg", "relu", "abs", "sqrt", "square"}
NEON_SUPPORTED_BINARY = {"add", "sub", "mul", "div"}


def _buf_name(node: IRNode) -> str:
    return f"buf_{node.node_id}"


def _c_float(val: float) -> str:
    s = repr(float(val))
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s + "f"


def _index_expr(in_shape: Tuple[int, ...], out_shape: Tuple[int, ...], idx_var: str, row_var: str, col_var: str) -> str:
    if in_shape == out_shape:
        return idx_var
    if in_shape == (1,) or in_shape == ():
        return "0"
    if len(out_shape) == 2:
        m, n = out_shape
        if in_shape == (n,) or in_shape == (1, n):
            return col_var
        if in_shape == (m, 1):
            return row_var
    raise ValueError(f"Unsupported broadcast index {in_shape} -> {out_shape}")


def _emit_scalar_unary(fn: str, x: str) -> str:
    if fn == "neg":
        return f"(-({x}))"
    if fn == "relu":
        return f"(({x}) > 0.0f ? ({x}) : 0.0f)"
    if fn == "exp":
        return f"expf({x})"
    if fn == "tanh":
        return f"tanhf({x})"
    if fn == "sigmoid":
        return f"(1.0f / (1.0f + expf(-({x}))))"
    if fn == "sqrt":
        return f"sqrtf({x})"
    if fn == "abs":
        return f"fabsf({x})"
    if fn == "square":
        return f"(({x}) * ({x}))"
    raise ValueError(f"Unknown unary op: {fn}")


def _emit_scalar_binary(fn: str, a: str, b: str) -> str:
    ops = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
    if fn not in ops:
        raise ValueError(f"Unknown binary op: {fn}")
    return f"(({a}) {ops[fn]} ({b}))"


def _emit_neon_unary(fn: str, x: str) -> str:
    if fn == "neg":
        return f"vnegq_f32({x})"
    if fn == "relu":
        return f"vmaxq_f32({x}, vdupq_n_f32(0.0f))"
    if fn == "abs":
        return f"vabsq_f32({x})"
    if fn == "sqrt":
        return f"vsqrtq_f32({x})"
    if fn == "square":
        return f"vmulq_f32({x}, {x})"
    raise ValueError(f"Unsupported NEON unary op: {fn}")


def _emit_neon_binary(fn: str, a: str, b: str) -> str:
    if fn == "add":
        return f"vaddq_f32({a}, {b})"
    if fn == "sub":
        return f"vsubq_f32({a}, {b})"
    if fn == "mul":
        return f"vmulq_f32({a}, {b})"
    if fn == "div":
        return f"vdivq_f32({a}, {b})"
    raise ValueError(f"Unsupported NEON binary op: {fn}")


def _can_vectorize_ew_neon(kernel: ScheduledKernel) -> bool:
    for n in kernel.nodes:
        if n.op == "UNARY" and n.attrs["fn"] not in NEON_SUPPORTED_UNARY:
            return False
        if n.op == "BINARY" and n.attrs["fn"] not in NEON_SUPPORTED_BINARY:
            return False
    # Ensure all external inputs are contiguous, scalar, row-bias, or col-broadcast
    out_shape = kernel.shape
    for inp in kernel.external_inputs:
        if inp.shape == out_shape or inp.shape in ((1,), ()):
            continue
        if len(out_shape) == 2 and inp.shape in ((out_shape[1],), (1, out_shape[1]), (out_shape[0], 1)):
            continue
        return False
    return True


def _emit_ew_kernel(kernel: ScheduledKernel, use_neon: bool) -> List[str]:
    out = kernel.output_node
    out_shape = out.shape
    out_size = out.size
    lines: List[str] = []
    lines.append(f"/* {kernel.describe()} */")
    lines.append(f"static void kernel_{kernel.kernel_id}(")
    params = [f"const float* __restrict {_buf_name(inp)}" for inp in kernel.external_inputs]
    params.append(f"float* __restrict {_buf_name(out)}")
    lines.append("    " + ",\n    ".join(params))
    lines.append(") {")

    ext_ids = {inp.node_id for inp in kernel.external_inputs}

    def emit_scalar_body(indent: str, idx_var: str, row_var: str, col_var: str) -> List[str]:
        body: List[str] = []
        for n in kernel.nodes:
            v = f"t_{n.node_id}"
            if n.op == "CONST":
                body.append(f"{indent}float {v} = {_c_float(n.attrs['value'])};")
            elif n.op == "UNARY":
                inp = n.inputs[0]
                src = (
                    f"{_buf_name(inp)}[{_index_expr(inp.shape, out_shape, idx_var, row_var, col_var)}]"
                    if inp.node_id in ext_ids
                    else f"t_{inp.node_id}"
                )
                body.append(f"{indent}float {v} = {_emit_scalar_unary(n.attrs['fn'], src)};")
            elif n.op == "BINARY":
                a, b = n.inputs
                sa = (
                    f"{_buf_name(a)}[{_index_expr(a.shape, out_shape, idx_var, row_var, col_var)}]"
                    if a.node_id in ext_ids
                    else f"t_{a.node_id}"
                )
                sb = (
                    f"{_buf_name(b)}[{_index_expr(b.shape, out_shape, idx_var, row_var, col_var)}]"
                    if b.node_id in ext_ids
                    else f"t_{b.node_id}"
                )
                body.append(f"{indent}float {v} = {_emit_scalar_binary(n.attrs['fn'], sa, sb)};")
        body.append(f"{indent}{_buf_name(out)}[{idx_var}] = t_{out.node_id};")
        return body

    is_2d = len(out_shape) == 2
    needs_2d_loop = is_2d and any(inp.shape != out_shape and inp.shape not in ((1,), ()) for inp in kernel.external_inputs)

    if use_neon and _can_vectorize_ew_neon(kernel):
        lines.append("#if defined(__ARM_NEON) || defined(__aarch64__)")
        if needs_2d_loop:
            m, n_cols = out_shape
            lines.append(f"    for (int r = 0; r < {m}; r++) {{")
            lines.append(f"        int row_off = r * {n_cols};")
            lines.append(f"        int c = 0;")
            lines.append(f"        for (; c + 4 <= {n_cols}; c += 4) {{")
            for n in kernel.nodes:
                v = f"v_{n.node_id}"
                if n.op == "CONST":
                    lines.append(f"            float32x4_t {v} = vdupq_n_f32({_c_float(n.attrs['value'])});")
                elif n.op == "UNARY":
                    inp = n.inputs[0]
                    src = _neon_load_2d(inp, out_shape, ext_ids)
                    lines.append(f"            float32x4_t {v} = {_emit_neon_unary(n.attrs['fn'], src)};")
                elif n.op == "BINARY":
                    a, b = n.inputs
                    sa = _neon_load_2d(a, out_shape, ext_ids)
                    sb = _neon_load_2d(b, out_shape, ext_ids)
                    lines.append(f"            float32x4_t {v} = {_emit_neon_binary(n.attrs['fn'], sa, sb)};")
            lines.append(f"            vst1q_f32(&{_buf_name(out)}[row_off + c], v_{out.node_id});")
            lines.append("        }")
            lines.append(f"        for (; c < {n_cols}; c++) {{")
            lines.append("            int idx = row_off + c;")
            lines.extend(emit_scalar_body("            ", "idx", "r", "c"))
            lines.append("        }")
            lines.append("    }")
        else:
            lines.append("    int i = 0;")
            lines.append(f"    for (; i + 4 <= {out_size}; i += 4) {{")
            for n in kernel.nodes:
                v = f"v_{n.node_id}"
                if n.op == "CONST":
                    lines.append(f"        float32x4_t {v} = vdupq_n_f32({_c_float(n.attrs['value'])});")
                elif n.op == "UNARY":
                    inp = n.inputs[0]
                    src = _neon_load_1d(inp, ext_ids)
                    lines.append(f"        float32x4_t {v} = {_emit_neon_unary(n.attrs['fn'], src)};")
                elif n.op == "BINARY":
                    a, b = n.inputs
                    sa = _neon_load_1d(a, ext_ids)
                    sb = _neon_load_1d(b, ext_ids)
                    lines.append(f"        float32x4_t {v} = {_emit_neon_binary(n.attrs['fn'], sa, sb)};")
            lines.append(f"        vst1q_f32(&{_buf_name(out)}[i], v_{out.node_id});")
            lines.append("    }")
            lines.append(f"    for (; i < {out_size}; i++) {{")
            lines.extend(emit_scalar_body("        ", "i", "0", "i"))
            lines.append("    }")
        lines.append("#else")

    # Scalar (or portable fallback) loop
    if needs_2d_loop:
        m, n_cols = out_shape
        lines.append(f"    for (int r = 0; r < {m}; r++) {{")
        lines.append(f"        for (int c = 0; c < {n_cols}; c++) {{")
        lines.append(f"            int idx = r * {n_cols} + c;")
        lines.extend(emit_scalar_body("            ", "idx", "r", "c"))
        lines.append("        }")
        lines.append("    }")
    else:
        lines.append(f"    for (int i = 0; i < {out_size}; i++) {{")
        lines.extend(emit_scalar_body("        ", "i", "0", "i"))
        lines.append("    }")

    if use_neon and _can_vectorize_ew_neon(kernel):
        lines.append("#endif")

    lines.append("}\n")
    return lines


def _neon_load_1d(inp: IRNode, ext_ids: set) -> str:
    if inp.node_id not in ext_ids:
        return f"v_{inp.node_id}"
    if inp.shape in ((1,), ()):
        return f"vdupq_n_f32({_buf_name(inp)}[0])"
    return f"vld1q_f32(&{_buf_name(inp)}[i])"


def _neon_load_2d(inp: IRNode, out_shape: Tuple[int, ...], ext_ids: set) -> str:
    if inp.node_id not in ext_ids:
        return f"v_{inp.node_id}"
    if inp.shape == out_shape:
        return f"vld1q_f32(&{_buf_name(inp)}[row_off + c])"
    if inp.shape in ((1,), ()):
        return f"vdupq_n_f32({_buf_name(inp)}[0])"
    m, n = out_shape
    if inp.shape in ((n,), (1, n)):
        return f"vld1q_f32(&{_buf_name(inp)}[c])"
    if inp.shape == (m, 1):
        return f"vdupq_n_f32({_buf_name(inp)}[r])"
    raise ValueError(f"Unsupported 2D NEON load {inp.shape} -> {out_shape}")


def _emit_epilogue_scalar(kernel: ScheduledKernel, acc_var: str, row_var: str, col_var: str, indent: str) -> Tuple[List[str], str]:
    mm = kernel.matmul_node
    assert mm is not None
    out_shape = kernel.shape
    ext_ids = {inp.node_id for inp in kernel.external_inputs}
    lines: List[str] = [f"{indent}float t_{mm.node_id} = {acc_var};"]
    for e in kernel.epilogue_nodes:
        v = f"t_{e.node_id}"
        if e.op == "CONST":
            lines.append(f"{indent}float {v} = {_c_float(e.attrs['value'])};")
        elif e.op == "UNARY":
            inp = e.inputs[0]
            src = (
                f"{_buf_name(inp)}[{_index_expr(inp.shape, out_shape, f'({row_var} * {out_shape[1]} + {col_var})', row_var, col_var)}]"
                if inp.node_id in ext_ids
                else f"t_{inp.node_id}"
            )
            lines.append(f"{indent}float {v} = {_emit_scalar_unary(e.attrs['fn'], src)};")
        elif e.op == "BINARY":
            a, b = e.inputs
            sa = (
                f"{_buf_name(a)}[{_index_expr(a.shape, out_shape, f'({row_var} * {out_shape[1]} + {col_var})', row_var, col_var)}]"
                if a.node_id in ext_ids
                else f"t_{a.node_id}"
            )
            sb = (
                f"{_buf_name(b)}[{_index_expr(b.shape, out_shape, f'({row_var} * {out_shape[1]} + {col_var})', row_var, col_var)}]"
                if b.node_id in ext_ids
                else f"t_{b.node_id}"
            )
            lines.append(f"{indent}float {v} = {_emit_scalar_binary(e.attrs['fn'], sa, sb)};")
    return lines, f"t_{kernel.output_node.node_id}"


def _emit_matmul_kernel(kernel: ScheduledKernel, use_neon: bool) -> List[str]:
    mm = kernel.matmul_node
    assert mm is not None
    a_node, b_node = mm.inputs
    out = kernel.output_node
    M, K, N = mm.attrs["M"], mm.attrs["K"], mm.attrs["N"]
    A = _buf_name(a_node)
    B = _buf_name(b_node)
    C = _buf_name(out)

    lines: List[str] = []
    lines.append(f"/* {kernel.describe()} */")
    lines.append(f"static void kernel_{kernel.kernel_id}(")
    params = [f"const float* __restrict {_buf_name(inp)}" for inp in kernel.external_inputs]
    params.append(f"float* __restrict {C}")
    lines.append("    " + ",\n    ".join(params))
    lines.append(") {")

    if not use_neon:
        # Clean scalar baseline matmul (i-j-k) + fused epilogue in registers
        lines.append(f"    for (int i = 0; i < {M}; i++) {{")
        lines.append(f"        for (int j = 0; j < {N}; j++) {{")
        lines.append("            float acc = 0.0f;")
        lines.append(f"            for (int k = 0; k < {K}; k++) {{")
        lines.append(f"                acc += {A}[i * {K} + k] * {B}[k * {N} + j];")
        lines.append("            }")
        if kernel.epilogue_nodes:
            epi_lines, final_var = _emit_epilogue_scalar(kernel, "acc", "i", "j", "            ")
            lines.extend(epi_lines)
            lines.append(f"            {C}[i * {N} + j] = {final_var};")
        else:
            lines.append(f"            {C}[i * {N} + j] = acc;")
        lines.append("        }")
        lines.append("    }")
    else:
        # Cache-tiled (64x64x64) + ARM NEON 4-wide FMA (i-k-j) matmul + fused epilogue
        lines.append(f"    memset({C}, 0, sizeof(float) * (size_t)({M} * {N}));")
        lines.append("    const int BM = 64, BN = 64, BK = 64;")
        lines.append(f"    for (int i0 = 0; i0 < {M}; i0 += BM) {{")
        lines.append(f"        int imax = (i0 + BM < {M}) ? (i0 + BM) : {M};")
        lines.append(f"        for (int k0 = 0; k0 < {K}; k0 += BK) {{")
        lines.append(f"            int kmax = (k0 + BK < {K}) ? (k0 + BK) : {K};")
        lines.append(f"            for (int j0 = 0; j0 < {N}; j0 += BN) {{")
        lines.append(f"                int jmax = (j0 + BN < {N}) ? (j0 + BN) : {N};")
        lines.append("                for (int i = i0; i < imax; i++) {")
        lines.append(f"                    float* c_row = &{C}[i * {N}];")
        lines.append("                    for (int k = k0; k < kmax; k++) {")
        lines.append(f"                        float a_val = {A}[i * {K} + k];")
        lines.append(f"                        const float* b_row = &{B}[k * {N}];")
        lines.append("                        int j = j0;")
        lines.append("#if defined(__ARM_NEON) || defined(__aarch64__)")
        lines.append("                        float32x4_t va = vdupq_n_f32(a_val);")
        lines.append("                        for (; j + 16 <= jmax; j += 16) {")
        lines.append("                            vst1q_f32(&c_row[j],      vfmaq_f32(vld1q_f32(&c_row[j]),      va, vld1q_f32(&b_row[j])));")
        lines.append("                            vst1q_f32(&c_row[j + 4],  vfmaq_f32(vld1q_f32(&c_row[j + 4]),  va, vld1q_f32(&b_row[j + 4])));")
        lines.append("                            vst1q_f32(&c_row[j + 8],  vfmaq_f32(vld1q_f32(&c_row[j + 8]),  va, vld1q_f32(&b_row[j + 8])));")
        lines.append("                            vst1q_f32(&c_row[j + 12], vfmaq_f32(vld1q_f32(&c_row[j + 12]), va, vld1q_f32(&b_row[j + 12])));")
        lines.append("                        }")
        lines.append("                        for (; j + 4 <= jmax; j += 4) {")
        lines.append("                            vst1q_f32(&c_row[j], vfmaq_f32(vld1q_f32(&c_row[j]), va, vld1q_f32(&b_row[j])));")
        lines.append("                        }")
        lines.append("#endif")
        lines.append("                        for (; j < jmax; j++) {")
        lines.append("                            c_row[j] += a_val * b_row[j];")
        lines.append("                        }")
        lines.append("                    }")
        lines.append("                }")
        lines.append("            }")
        lines.append("        }")
        if kernel.epilogue_nodes:
            # Apply fused epilogue immediately while tile rows [i0..imax) are hot in L1 cache!
            lines.append("        for (int i = i0; i < imax; i++) {")
            lines.append(f"            for (int j = 0; j < {N}; j++) {{")
            lines.append(f"                float acc = {C}[i * {N} + j];")
            epi_lines, final_var = _emit_epilogue_scalar(kernel, "acc", "i", "j", "                ")
            lines.extend(epi_lines)
            lines.append(f"                {C}[i * {N} + j] = {final_var};")
            lines.append("            }")
            lines.append("        }")
        lines.append("    }")

    lines.append("}\n")
    return lines


def _emit_reduce_kernel(kernel: ScheduledKernel) -> List[str]:
    inp = kernel.external_inputs[0]
    out = kernel.output_node
    in_shape = inp.shape
    op = kernel.reduce_op  # "SUM" or "MAX"

    lines: List[str] = []
    lines.append(f"/* {kernel.describe()} */")
    lines.append(f"static void kernel_{kernel.kernel_id}(const float* __restrict {_buf_name(inp)}, float* __restrict {_buf_name(out)}) {{")

    if len(in_shape) == 2 and out.shape == (in_shape[0], 1):
        rows, cols = in_shape
        lines.append(f"    for (int r = 0; r < {rows}; r++) {{")
        lines.append(f"        const float* row = &{_buf_name(inp)}[r * {cols}];")
        if op == "SUM":
            lines.append("        float acc = 0.0f;")
            lines.append(f"        for (int c = 0; c < {cols}; c++) acc += row[c];")
        else:
            lines.append("        float acc = -FLT_MAX;")
            lines.append(f"        for (int c = 0; c < {cols}; c++) if (row[c] > acc) acc = row[c];")
        lines.append(f"        {_buf_name(out)}[r] = acc;")
        lines.append("    }")
    else:
        total = inp.size
        if op == "SUM":
            lines.append("    float acc = 0.0f;")
            lines.append(f"    for (int i = 0; i < {total}; i++) acc += {_buf_name(inp)}[i];")
        else:
            lines.append("    float acc = -FLT_MAX;")
            lines.append(f"    for (int i = 0; i < {total}; i++) if ({_buf_name(inp)}[i] > acc) acc = {_buf_name(inp)}[i];")
        lines.append(f"    {_buf_name(out)}[0] = acc;")

    lines.append("}\n")
    return lines


def generate_c_source(schedule: CompiledSchedule, use_neon: bool = True) -> str:
    lines: List[str] = [
        "#ifndef _POSIX_C_SOURCE",
        "#define _POSIX_C_SOURCE 200809L",
        "#endif",
        "#include <stdlib.h>",
        "#include <string.h>",
        "#include <math.h>",
        "#include <float.h>",
        "#include <time.h>",
        "#if defined(__ARM_NEON) || defined(__aarch64__)",
        "#include <arm_neon.h>",
        "#endif",
        "",
    ]

    for k in schedule.kernels:
        if k.kind == "ELEMENTWISE":
            lines.extend(_emit_ew_kernel(k, use_neon=use_neon))
        elif k.kind == "MATMUL":
            lines.extend(_emit_matmul_kernel(k, use_neon=use_neon))
        elif k.kind == "REDUCE":
            lines.extend(_emit_reduce_kernel(k))

    # Entrypoint: double run_graph(const float** inputs, float* output, int iters)
    lines.append("double run_graph(const float** inputs, float* output, int iters) {")
    for idx, inp in enumerate(schedule.input_nodes):
        lines.append(f"    const float* {_buf_name(inp)} = inputs[{idx}];")

    inter_nodes = [
        k.output_node for k in schedule.kernels if k.output_node.node_id != schedule.root.node_id
    ]
    for node in inter_nodes:
        lines.append(f"    float* {_buf_name(node)} = (float*)malloc(sizeof(float) * (size_t){node.size});")

    lines.append(f"    float* {_buf_name(schedule.root)} = output;")
    lines.append("    struct timespec t0, t1;")
    lines.append("    clock_gettime(CLOCK_MONOTONIC, &t0);")
    lines.append("    for (int _it = 0; _it < iters; _it++) {")
    for k in schedule.kernels:
        args = ", ".join([_buf_name(inp) for inp in k.external_inputs] + [_buf_name(k.output_node)])
        lines.append(f"        kernel_{k.kernel_id}({args});")
    lines.append("    }")
    lines.append("    clock_gettime(CLOCK_MONOTONIC, &t1);")

    for node in inter_nodes:
        lines.append(f"    free({_buf_name(node)});")

    lines.append("    double ms = ((double)(t1.tv_sec - t0.tv_sec) * 1000.0) + ((double)(t1.tv_nsec - t0.tv_nsec) * 1e-6);")
    lines.append("    return ms / (double)iters;")
    lines.append("}")
    return "\n".join(lines)


_LIB_CACHE: Dict[str, Tuple[ctypes.CDLL, Path]] = {}
_CACHE_DIR = Path(tempfile.gettempdir()) / "simple_compiler_accel_cache"


def run_c_backend(
    schedule: CompiledSchedule,
    use_neon: bool = True,
    warmup: int = 0,
    iters: int = 1,
) -> Tuple[array.array, float, str]:
    c_src = generate_c_source(schedule, use_neon=use_neon)
    cc = shutil.which("clang") or shutil.which("gcc")
    if not cc:
        raise RuntimeError("No C compiler (clang or gcc) found on PATH")

    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    mode_tag = "neon" if use_neon else "scalar"
    key = hashlib.sha256((mode_tag + "\n" + c_src).encode("utf-8")).hexdigest()[:16]
    ext = ".dylib" if platform.system() == "Darwin" else ".so"

    if key in _LIB_CACHE:
        lib = _LIB_CACHE[key][0]
    else:
        src_path = _CACHE_DIR / f"accel_{mode_tag}_{key}.c"
        lib_path = _CACHE_DIR / f"accel_{mode_tag}_{key}{ext}"
        if not lib_path.exists():
            src_path.write_text(c_src, encoding="utf-8")
            flags = ["-O3"] if use_neon else ["-O2", "-fno-tree-vectorize"]
            if not use_neon and "clang" in Path(cc).name:
                flags.append("-fno-slp-vectorize")
            cmd = [cc, *flags, "-shared", "-fPIC", str(src_path), "-o", str(lib_path), "-lm"]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"C accelerator build failed:\n{res.stderr}")
        lib = ctypes.CDLL(str(lib_path))
        lib.run_graph.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]
        lib.run_graph.restype = ctypes.c_double
        _LIB_CACHE[key] = (lib, lib_path)

    # Prepare zero-copy pointers to input float32 arrays
    n_in = len(schedule.input_nodes)
    in_ptrs = (ctypes.c_void_p * max(1, n_in))()
    keepalive = []
    for idx, inp in enumerate(schedule.input_nodes):
        assert inp.data is not None
        keepalive.append(inp.data)
        addr, _ = inp.data.buffer_info()
        in_ptrs[idx] = addr

    out_arr = array.array("f", [0.0]) * schedule.root.size
    out_addr, _ = out_arr.buffer_info()
    out_ptr = ctypes.cast(out_addr, ctypes.POINTER(ctypes.c_float))

    if warmup > 0:
        lib.run_graph(in_ptrs, out_ptr, warmup)
    avg_ms = float(lib.run_graph(in_ptrs, out_ptr, max(1, iters)))
    return out_arr, avg_ms, c_src
