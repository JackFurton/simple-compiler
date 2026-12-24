# Simple Compiler

A modular compiler, virtual machine, and mini-accelerator stack — featuring a scripting language with Python/C bytecode VMs, an AOT C transpiler (with closures & Mark-and-Sweep GC), an interactive step-debugger, and a lazy Tensor IR compiler targeting ARM NEON SIMD, Apple Silicon Metal GPUs, and a Trainium-style SRAM/DMA simulator.

## Architecture

```mermaid
flowchart TD
    Source["Source Code (.lang)"] --> Lexer["Lexer (Tokens)"]
    Lexer --> Parser["Parser (AST)"]
    Parser --> Optimizer["AST Optimizer"]
    Optimizer --> Bytecode["Bytecode Compiler"]
    Optimizer --> CTranspiler["C Transpiler"]
    Bytecode --> VM["Python Stack VM"]
    Bytecode --> CVM["Native C Bytecode VM (c_vm)"]
    CTranspiler --> Native["Native Executable (GCC / Clang + GC)"]

    Tensor["Lazy Tensor IR (src/accel)"] --> Fusion["Operator & Epilogue Fusion"]
    Fusion --> NEON["ARM NEON SIMD C"]
    Fusion --> Metal["Apple Silicon GPU (Metal)"]
    Fusion --> Trainium["Mini-Trainium SRAM/DMA Sim"]
```

## Quick Start

```bash
# Start the interactive REPL
python3 main.py

# Run a source program (Python VM)
python3 main.py examples/fibonacci.lang

# Compile to standalone bytecode (.langc) and run on Python VM or Native C VM
python3 main.py -c examples/fibonacci.lang
python3 main.py examples/fibonacci.langc
python3 main.py --c-vm examples/fibonacci.langc

# Build standalone native executable via C backend (with closures & Mark-and-Sweep GC)
python3 main.py --build examples/gc_and_closures_native.lang -o demo
./demo

# Run with interactive step-debugger
python3 main.py --debug examples/debugger_demo.lang

# Run the Mini-Accelerator demo (Tensor IR -> Fusion -> .metal GPU & Trainium ISA)
python3 examples/accel_demo.py

# Run the 4-way VM/AOT benchmarks and CPU/SIMD/Metal GPU hardware benchmarks
python3 benchmarks/run_benchmarks.py
python3 benchmarks/accel_benchmarks.py
```

## Language at a Glance

```javascript
// Classes & Inheritance
class Animal {
    init(name) {
        this.name = name;
    }
    speak() {
        return this.name + " makes a sound.";
    }
}

class Dog < Animal {
    speak() {
        return super.speak() + " Woof!";
    }
}

// Closures & First-Class Functions
fn make_counter(start) {
    let count = start;
    fn increment() {
        count = count + 1;
        return count;
    }
    return increment;
}

// Collections & Standard Library
let puppy = Dog("Daisy");
print puppy.speak();

let counter = make_counter(10);
print counter(); // 11
print counter(); // 12

let list = [1, 2, 3];
append(list, 4);
let squares = map(fn(x) { return x * x; }, list);
let total = reduce(fn(a, b) { return a + b; }, squares, 0);
print "Sum of squares: ${total}"; // Sum of squares: 30

// Exception Handling
try {
    throw "Invalid operation";
} catch (err) {
    print "Caught: " + err;
}
```

## Testing & Benchmarks

Run the test suite across all compiler components:

```bash
python3 tests/run_tests.py
```

See [benchmarks/README.md](benchmarks/README.md) for both the 4-way execution engine benchmarks (Interpreter vs Python VM vs Native C VM vs AOT C) and the Mini-Accelerator hardware benchmarks (Scalar C vs ARM NEON SIMD vs Apple Metal GPU vs Trainium Simulator).
