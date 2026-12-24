# Benchmarks

A 4-way execution engine benchmark suite comparing all four runtimes in `simple-compiler` on the same `.lang` workloads:

1. **Tree-Walk Interpreter** (`src/interpreter.py`) — Python AST walker
2. **Python Bytecode VM** (`src/vm.py`) — Python stack-based VM
3. **Native C Bytecode VM** (`c_vm/lang_vm.c`) — C11 computed-goto VM (`-O3`) executing `.langc` bytecode with Mark-and-Sweep GC
4. **AOT C Native** (`src/c_transpiler.py` + `src/runtime.h`) — Ahead-of-time C transpiler compiled with `-O2`, lexical closures, FNV-1a hash tables, and Mark-and-Sweep GC

## Results

Measured on Apple Silicon (`clang`, median of 3 runs after warmup, pure in-process execution time excluding parsing, compilation, and subprocess startup; exact output parity verified across all 4 engines):

| Benchmark | Interpreter (Py) | Python VM | Native C VM (`.langc`) | AOT C (`-O2`) | C VM vs Py VM | AOT C vs Py VM | AOT C vs Interp |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fib_recursive` | 309.8 ms | 1089.2 ms | 3.16 ms | 0.454 ms | **345x** | **2399x** | **682x** |
| `tight_loop` | 302.6 ms | 1165.1 ms | 2.72 ms | 0.248 ms | **428x** | **4698x** | **1220x** |
| `prime_sieve` | 63.32 ms | 264.8 ms | 0.645 ms | 0.069 ms | **411x** | **3838x** | **918x** |
| `closures_heavy` | 142.8 ms | 501.8 ms | 1.55 ms | 0.306 ms | **324x** | **1640x** | **467x** |
| `oop_dispatch` | 200.8 ms | 829.5 ms | 3.06 ms | 0.918 ms | **271x** | **904x** | **219x** |
| `dict_stress` | 24.18 ms | 105.1 ms | 1.59 ms | 1.43 ms | **66.0x** | **73.8x** | **17.0x** |
| `higher_order` | 18.16 ms | 70.05 ms | 0.262 ms | 0.081 ms | **267x** | **865x** | **224x** |
| `gc_churn` | 58.64 ms | 227.0 ms | 3.62 ms | 3.14 ms | **62.6x** | **72.3x** | **18.7x** |
| **Geometric Mean** | — | — | — | — | **222x** | **859x** | **220x** |

## Workloads

- `01_fib_recursive.lang` — Recursive `fib(24)` (call frame & recursion overhead)
- `02_tight_loop.lang` — 100,000-iteration integer arithmetic & branch loop
- `03_prime_sieve.lang` — Prime counting & list collection up to 3,000
- `04_closures_heavy.lang` — 50,000 closure calls mutating captured upvalues
- `05_oop_dispatch.lang` — 25,000 inherited method calls (`super`) & field mutations
- `06_dict_stress.lang` — 4,000 string-keyed hash table inserts + 4,000 lookups
- `07_higher_order.lang` — Chained `filter` → `map` → `reduce` over 4,000 items with capturing closures
- `08_gc_churn.lang` — 10,000 rounds allocating cyclic lists, dicts, and strings under GC

## Running

```bash
# Run full benchmark suite (default 3 measured runs + 1 warmup per engine)
python3 benchmarks/run_benchmarks.py

# Run more iterations or filter to specific benchmarks
python3 benchmarks/run_benchmarks.py --runs 5 --filter fib

# Export results as Markdown or JSON
python3 benchmarks/run_benchmarks.py --markdown
python3 benchmarks/run_benchmarks.py --json
```

---

# Mini-Accelerator Hardware Benchmarks (CPU SIMD vs Apple Silicon GPU vs Trainium Sim)

Compares the shared lazy Tensor IR + Operator/Epilogue Fusion compiler (`src/accel/`) across:

1. **Scalar C** (`-O2 -fno-tree-vectorize`) — baseline CPU loops
2. **ARM NEON SIMD C** (`-O3`, explicit `<arm_neon.h>` 4-wide FMA + `64×64` cache-tiled matmul)
3. **Apple Silicon Metal GPU** (live-compiled `.metal` shaders + `16×16` threadgroup shared-memory tiled matmul + register epilogue fusion)
4. **Mini-Trainium / NKI Simulator** (explicit HBM ↔ SBUF/PSUM DMA + systolic Tensor Engine + Vector Engine roofline model)

## Hardware Showdown (Apple M5)

| Workload | Ops→Kernels | Scalar C | ARM NEON SIMD | Metal (`Apple M5`) | NEON vs Scalar | Metal vs Scalar | Trainium Sim | AI (FLOP/B) | Roofline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `fused_ew_2M` | 6→1 | 0.879 ms | 0.255 ms | 0.607 ms | **3.45x** | **1.45x** | 0.066 ms | 0.56 | MEMORY-BOUND |
| `matmul_512` | 1→1 | 82.08 ms | 4.13 ms | 1.91 ms | **19.9x** | **43.0x** | 0.081 ms | 15.06 | MEMORY-BOUND |
| `mlp_fused_512` | 3→1 | 82.32 ms | 4.00 ms | 1.91 ms | **20.6x** | **43.1x** | 0.084 ms | 15.07 | MEMORY-BOUND |
| `mlp_fused_1024` | 3→1 | 1033.8 ms | 41.58 ms | 3.15 ms | **24.9x** | **328x** | 0.639 ms | 15.52 | COMPUTE-BOUND |
| `softmax_1024x512` | 5→4 | 1.05 ms | 0.893 ms | 0.085 ms | **1.17x** | **12.4x** | 0.027 ms | 0.33 | MEMORY-BOUND |

> Notice `matmul_512` vs `mlp_fused_512` on Metal GPU (`1.91 ms` vs `1.91 ms`): fusing `+ bias` and `relu()` into the matmul register epilogue eliminates the intermediate memory round-trip completely!

```bash
# Run the interactive walkthrough (IR -> Fusion -> .metal -> Trainium NKI ISA + Roofline)
python3 examples/accel_demo.py

# Run the live hardware benchmark showdown
python3 benchmarks/accel_benchmarks.py
```
