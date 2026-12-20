#!/usr/bin/env python3

import sys
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from compiler import Compiler


class TestCBytecodeVM(unittest.TestCase):
    def setUp(self):
        self.compiler = Compiler()
        self.cc = shutil.which("clang") or shutil.which("gcc")
        self.c_vm_bin = self.compiler.ensure_c_vm_built(cc=self.cc) if self.cc else None

    def _run_c_vm(self, source: str, gc_stress: bool = False, extra_args=None):
        self.assertIsNotNone(self.c_vm_bin, "C compiler required for C Bytecode VM tests")
        with tempfile.TemporaryDirectory() as tmpdir:
            src_path = Path(tmpdir) / "prog.lang"
            langc_path = Path(tmpdir) / "prog.langc"
            src_path.write_text(source, encoding="utf-8")
            self.compiler.compile_to_file(str(src_path), str(langc_path))

            cmd = [self.c_vm_bin]
            if gc_stress:
                cmd.append("--gc-stress")
            if extra_args:
                cmd.extend(extra_args)
            cmd.append(str(langc_path))

            proc = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"C-VM failed:\n{proc.stderr}")
            return proc.stdout, proc.stderr

    def _assert_matches_python_vm(self, source: str, gc_stress: bool = True):
        vm_out = []
        Compiler(output_callback=lambda x: vm_out.append(str(x))).run(source)

        if self.c_vm_bin:
            stdout, _ = self._run_c_vm(source, gc_stress=False)
            self.assertEqual(vm_out, stdout.splitlines(), "Python VM and C-VM outputs differed")
            if gc_stress:
                stress_out, _ = self._run_c_vm(source, gc_stress=True)
                self.assertEqual(vm_out, stress_out.splitlines(), "Python VM and C-VM (gc-stress) differed")
        return vm_out

    def test_arithmetic_loops_and_recursion(self):
        source = """
        fn fib(n) {
            if (n <= 1) { return n; }
            return fib(n - 1) + fib(n - 2);
        }
        print fib(12);

        let total = 0;
        for (x in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) {
            if (x == 3) { continue; }
            if (x == 9) { break; }
            total += x;
        }
        print total;
        """
        out = self._assert_matches_python_vm(source)
        self.assertEqual(out, ["144", "33"])

    def test_closures_and_upvalue_closing(self):
        demo = (Path(__file__).parent.parent / "examples" / "closures_demo.lang").read_text(encoding="utf-8")
        self._assert_matches_python_vm(demo, gc_stress=True)

    def test_classes_inheritance_and_super(self):
        source = """
        class Animal {
            init(name) {
                this.name = name;
            }
            speak() {
                return this.name + " speaks";
            }
        }
        class Dog < Animal {
            init(name, breed) {
                super.init(name);
                this.breed = breed;
            }
            speak() {
                return super.speak() + " (Woof, " + this.breed + ")";
            }
        }
        let d = Dog("Rex", "Husky");
        print d.speak();
        """
        out = self._assert_matches_python_vm(source)
        self.assertEqual(out, ["Rex speaks (Woof, Husky)"])

    def test_exceptions_and_callback_unwinding(self):
        source = """
        fn risky(x) {
            if (x == 0) {
                throw "zero_error";
            }
            return 100 / x;
        }

        try {
            print risky(4);
            print risky(0);
            print "unreachable";
        } catch (e) {
            print "caught: " + e;
        }

        try {
            let x = 10 / 0;
            print x;
        } catch (err) {
            print "div0: " + err;
        }

        try {
            map(fn(x) {
                if (x == 3) { throw "stop_at_3"; }
                return x * 2;
            }, [1, 2, 3, 4]);
        } catch (e) {
            print "map_err: " + e;
        }
        """
        out = self._assert_matches_python_vm(source)
        self.assertEqual(out, ["25.0", "caught: zero_error", "div0: Division by zero", "map_err: stop_at_3"])

    def test_higher_order_and_collections(self):
        source = """
        let nums = [1, 2, 3, 4, 5, 6];
        let res = reduce(
            fn(a, b) { return a + b; },
            map(fn(x) { return x * x; }, filter(fn(x) { return x % 2 == 0; }, nums)),
            0
        );
        print res;

        let d = {"a": 10, "b": 20};
        d["c"] = 30;
        print d["a"] + d["b"] + d["c"];
        print len(keys(d));
        """
        out = self._assert_matches_python_vm(source)
        self.assertEqual(out, ["56", "60", "3"])

    def test_gc_cycles_and_time_flag(self):
        if not self.c_vm_bin:
            return
        source = """
        let i = 0;
        while (i < 400) {
            let a = [i];
            let b = [i + 1];
            append(a, b);
            append(b, a);
            i += 1;
        }
        let freed = gc();
        let stats = gc_stats();
        print stats["total_freed"] >= 400;
        print freed >= 0;
        """
        stdout, stderr = self._run_c_vm(source, gc_stress=False, extra_args=["--time", "--gc-debug"])
        self.assertEqual(stdout.splitlines(), ["True", "True"])
        self.assertIn("EXEC_MS=", stderr)
        self.assertIn("[C-VM GC]", stderr)

    def test_cli_c_vm_flag_source_and_langc(self):
        if not self.c_vm_bin:
            return
        main_py = Path(__file__).parent.parent / "main.py"
        with tempfile.TemporaryDirectory() as tmpdir:
            src_path = Path(tmpdir) / "hello.lang"
            langc_path = Path(tmpdir) / "hello.langc"
            src_path.write_text('print "hello from c-vm";', encoding="utf-8")

            r1 = subprocess.run([sys.executable, str(main_py), "--c-vm", str(src_path)], capture_output=True, text=True)
            self.assertEqual(r1.returncode, 0, r1.stderr)
            self.assertEqual(r1.stdout.strip(), "hello from c-vm")

            self.compiler.compile_to_file(str(src_path), str(langc_path))
            r2 = subprocess.run([sys.executable, str(main_py), "--c-vm", str(langc_path)], capture_output=True, text=True)
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertEqual(r2.stdout.strip(), "hello from c-vm")


if __name__ == "__main__":
    unittest.main()
