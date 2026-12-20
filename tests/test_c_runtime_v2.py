#!/usr/bin/env python3

import sys
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from compiler import Compiler
from interpreter import interpret_string


class TestCRuntimeV2(unittest.TestCase):
    def setUp(self):
        self.compiler = Compiler()
        self.cc = shutil.which("clang") or shutil.which("gcc")

    def _run_native(
        self,
        source: str,
        gc_stress: bool = False,
        gc_debug: bool = False,
        extra_cflags=None,
    ):
        self.assertIsNotNone(self.cc, "No C compiler (clang/gcc) found")
        with tempfile.TemporaryDirectory() as tmpdir:
            src_path = Path(tmpdir) / "prog.lang"
            bin_path = Path(tmpdir) / "prog"
            src_path.write_text(source, encoding="utf-8")

            cflags = ["-Wall", "-Wextra", "-Wno-unused-function", "-Werror"]
            if extra_cflags:
                cflags.extend(extra_cflags)

            self.compiler.build_native(
                str(src_path),
                str(bin_path),
                cc=self.cc,
                gc_stress=gc_stress,
                gc_debug=gc_debug,
                extra_cflags=cflags,
            )
            proc = subprocess.run([str(bin_path)], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"Binary failed:\n{proc.stderr}")
            return proc.stdout, proc.stderr

    def _assert_matches_vm_and_interp(self, source: str, check_interp: bool = True, gc_stress: bool = True):
        vm_out = []
        Compiler(output_callback=lambda x: vm_out.append(str(x))).run(source)

        if check_interp:
            interp_out = []
            interpret_string(source, output_callback=lambda x: interp_out.append(str(x)))
            self.assertEqual(vm_out, interp_out, "VM and Interpreter differed")

        if self.cc:
            c_stdout, _ = self._run_native(source, gc_stress=False)
            c_out = c_stdout.splitlines()
            self.assertEqual(vm_out, c_out, "VM and C native differed")

            if gc_stress:
                stress_stdout, _ = self._run_native(source, gc_stress=True)
                self.assertEqual(vm_out, stress_stdout.splitlines(), "VM and C GC_STRESS differed")

        return vm_out

    def test_closures_demo_native_parity(self):
        demo_path = Path(__file__).parent.parent / "examples" / "closures_demo.lang"
        source = demo_path.read_text(encoding="utf-8")
        self._assert_matches_vm_and_interp(source, check_interp=True, gc_stress=True)

    def test_counter_and_shared_upvalues(self):
        source = """
        fn make_counter(start) {
            let count = start;
            fn inc() {
                count += 1;
                return count;
            }
            fn dec() {
                count -= 1;
                return count;
            }
            return [inc, dec];
        }

        let pair = make_counter(10);
        let inc = pair[0];
        let dec = pair[1];
        print inc();
        print inc();
        print dec();
        print inc();
        """
        out = self._assert_matches_vm_and_interp(source)
        self.assertEqual(out, ["11", "12", "11", "12"])

    def test_transitive_nested_closures(self):
        source = """
        fn level1(a) {
            let x = a * 2;
            fn level2(b) {
                fn level3(c) {
                    x = x + 1;
                    return x + b + c;
                }
                return level3;
            }
            return level2;
        }
        let f = level1(5)(10);
        print f(1);
        print f(1);
        """
        out = self._assert_matches_vm_and_interp(source)
        self.assertEqual(out, ["22", "23"])

    def test_loop_iteration_closures(self):
        source = """
        let fns = [];
        for (x in [10, 20, 30]) {
            append(fns, fn() { return x * 2; });
        }
        print fns[0]();
        print fns[1]();
        print fns[2]();

        let while_fns = [];
        let i = 0;
        while (i < 3) {
            let captured = i + 100;
            append(while_fns, fn() { return captured; });
            i += 1;
        }
        print while_fns[0]();
        print while_fns[1]();
        print while_fns[2]();
        """
        out = self._assert_matches_vm_and_interp(source)
        self.assertEqual(out, ["20", "40", "60", "100", "101", "102"])

    def test_recursive_and_mutually_recursive_nested_functions(self):
        source = """
        fn make_math() {
            fn fact(n) {
                if (n <= 1) { return 1; }
                return n * fact(n - 1);
            }
            fn is_even(n) {
                if (n == 0) { return true; }
                return is_odd(n - 1);
            }
            fn is_odd(n) {
                if (n == 0) { return false; }
                return is_even(n - 1);
            }
            return [fact, is_even, is_odd];
        }

        let m = make_math();
        print m[0](6);
        print m[1](8);
        print m[1](7);
        print m[2](7);
        """
        # Note: mutual recursion inside blocks is supported in C backend & interpreter
        if self.cc:
            c_out, _ = self._run_native(source, gc_stress=True)
            self.assertEqual(c_out.splitlines(), ["720", "true", "false", "true"])

    def test_lambda_capturing_this_in_class_method(self):
        source = """
        class Scaler {
            init(factor) {
                this.factor = factor;
                this.callback = fn(x) { return x * this.factor; };
            }
            make_adder(offset) {
                return fn(v) {
                    return v * this.factor + offset;
                };
            }
        }

        let s = Scaler(3);
        let f = s.make_adder(5);
        print f(10);
        print s.callback(7);
        print map(s.make_adder(1), [1, 2, 3]);
        """
        out = self._assert_matches_vm_and_interp(source, check_interp=False)
        self.assertEqual(out, ["35", "21", "[4, 7, 10]"])

    def test_closures_with_higher_order_builtins_and_exceptions(self):
        source = """
        fn scale_and_sum(factor, nums) {
            let calls = 0;
            let scaled = map(fn(x) {
                calls += 1;
                return x * factor;
            }, nums);
            let total = reduce(fn(a, b) { return a + b; }, scaled, 0);
            return [total, calls];
        }
        print scale_and_sum(10, [1, 2, 3, 4]);

        let saved_err = nil;
        try {
            throw "boom";
        } catch (err) {
            saved_err = fn() { return "captured: " + err; };
        }
        print saved_err();
        """
        out = self._assert_matches_vm_and_interp(source)
        self.assertEqual(out, ["[100, 4]", "captured: boom"])

    def test_gc_reclaims_cycles_and_bounded_memory_in_loops(self):
        if not self.cc:
            return
        source = """
        fn make_garbage_cycle() {
            let a = [1, 2, 3];
            let b = [4, 5, 6];
            append(a, b);
            append(b, a);
            let d = {"self": nil, "data": "cycle_payload"};
            d["self"] = d;
            return nil;
        }

        let baseline = gc_stats()["live_objects"];
        let i = 0;
        while (i < 500) {
            make_garbage_cycle();
            i += 1;
        }
        let freed = gc();
        let after = gc_stats();
        print freed >= 0;
        print after["total_freed"] >= 2000;
        print after["live_objects"] <= baseline + 20;
        """
        stdout, _ = self._run_native(source, gc_stress=False)
        self.assertEqual(stdout.splitlines(), ["true", "true", "true"])

    def test_gc_preserves_running_closure_after_dropping_global_ref(self):
        if not self.cc:
            return
        source = """
        let holder = nil;
        fn make_self_clearing() {
            let secret = "still_alive_" + "42";
            fn run() {
                holder = nil;
                gc();
                return secret;
            }
            return run;
        }
        holder = make_self_clearing();
        print holder();
        """
        stdout, _ = self._run_native(source, gc_stress=True)
        self.assertEqual(stdout.splitlines(), ["still_alive_42"])

    def test_dynamic_hash_tables_beyond_64_limit(self):
        if not self.cc:
            return
        # Test dict > 200 entries, instance > 80 fields, class > 70 methods
        method_defs = "\n".join(
            f"    m{i}() {{ return {i}; }}" for i in range(75)
        )
        field_sets = "\n".join(
            f"inst.f{i} = {i * 2};" for i in range(85)
        )
        source = f"""
        let d = {{}};
        let i = 0;
        while (i < 220) {{
            d["k_" + str(i)] = i * 3;
            i += 1;
        }}
        print len(d);
        print d["k_0"];
        print d["k_150"];
        print d["k_219"];
        d["k_150"] = 9999;
        print d["k_150"];
        print len(keys(d));
        print len(values(d));

        class BigClass {{
        {method_defs}
        }}

        let inst = BigClass();
        {field_sets}
        print inst.m0();
        print inst.m74();
        print inst.f0;
        print inst.f84;
        """
        stdout, _ = self._run_native(source, gc_stress=False)
        self.assertEqual(
            stdout.splitlines(),
            ["220", "0", "450", "657", "9999", "220", "220", "0", "74", "0", "168"],
        )

    def test_cli_gc_stress_and_gc_debug_flags(self):
        if not self.cc:
            return
        main_py = Path(__file__).parent.parent / "main.py"
        with tempfile.TemporaryDirectory() as tmpdir:
            src_path = Path(tmpdir) / "gc_cli.lang"
            bin_path = Path(tmpdir) / "gc_cli_bin"
            src_path.write_text(
                """
                let s = "hello " + "gc";
                gc();
                print s;
                """,
                encoding="utf-8",
            )
            res = subprocess.run(
                [sys.executable, str(main_py), "--build", "--gc-stress", "--gc-debug", str(src_path), "-o", str(bin_path)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            run = subprocess.run([str(bin_path)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(run.stdout.strip(), "hello gc")
            self.assertIn("[GC] collect #", run.stderr)


if __name__ == "__main__":
    unittest.main()
