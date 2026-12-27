"""설치된 휠의 시험. `python tests/test_python_binding.py`로 실행한다. NumPy 말고는 필요 없다."""

import ast
import copy
import os
import pathlib
import sys
import threading
import unittest
from importlib import metadata
from unittest import mock

import numpy as np

import rust_adaptive_compute_engine as ace

STUB = pathlib.Path(__file__).resolve().parent.parent / "rust_adaptive_compute_engine.pyi"
rng = np.random.default_rng(7)


def values(*shape):
    return rng.standard_normal(shape, dtype=np.float32)


def error(got, want):
    return np.linalg.norm(got - want) / np.linalg.norm(want)


def q4k(inputs, outputs):
    """배율만 정상 크기로 바꾼 난수 블록."""
    data = rng.integers(0, 256, (outputs, inputs // 256, 144), dtype=np.uint8)
    data[:, :, :4] = np.frombuffer(np.array([1e-3, 1e-3], "<f2").tobytes(), np.uint8)
    return data.reshape(outputs, -1)


def attention_program(width=32):
    b = ace.ProgramBuilder(width)
    x = b.input()
    q, k, v = (b.matmul(x, ace.Weight.from_f32(values(width, width) / 8)) for _ in range(3))
    y = b.attention(q, k, v, heads=2, rotary_base=10_000.0)
    return b.finish(b.binary("add", x, y))


class Cpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = ace.Engine(cpu_only=True, cache=False)
        cls.w = values(5, 7)
        cls.kernel = cls.engine.compile(ace.Program.matmul(ace.Weight.from_f32(cls.w)))

    def test_product_and_report(self):
        x = values(40, 7)
        y, report = self.kernel.run(x)
        self.assertEqual((y.shape, y.dtype), ((40, 5), np.float32))
        self.assertLess(error(y, x @ self.w.T), 1e-6)
        self.assertEqual((report.rows, report.gpu_rows, report.recovered), (40, 0, None))
        self.assertGreater(report.elapsed, 0)
        self.assertIsNone(self.engine.gpu_name)
        self.assertIn("no usable GPU", self.kernel.gpu_error)
        self.assertEqual(self.kernel.run(values(0, 7))[0].shape, (0, 5))

    def test_memory_layouts(self):
        # 열 우선 배열을 그대로 읽으면 오류 없이 뒤집힌 답이 나온다.
        x = values(7, 7)
        want, _ = self.kernel.run(x)
        for other in (np.asfortranarray(x), x.T.copy().T, np.repeat(x, 2, 0)[::2]):
            np.testing.assert_array_equal(self.kernel.run(other)[0], want)
        weight = ace.Weight.from_f32(np.asfortranarray(self.w))
        np.testing.assert_array_equal(weight.dequantize(), self.w)

    def test_out(self):
        x, out = values(9, 7), np.empty((9, 5), np.float32)
        y, _ = self.kernel.run(x, out=out)
        self.assertIs(y, out)
        np.testing.assert_array_equal(out, self.kernel.run(x)[0])
        frozen = out.copy()
        frozen.flags.writeable = False
        for bad in (out[:8], np.empty((9, 5), np.float32, order="F"), frozen):
            with self.assertRaises(ValueError):
                self.kernel.run(x, out=bad)
        square = self.engine.compile(ace.Program.matmul(ace.Weight.from_f32(values(7, 7))))
        with self.assertRaises(ValueError):
            square.run(x, out=x)

    def test_wrong_arguments(self):
        for bad in (np.zeros((2, 7)), np.zeros(7, np.float32), [[0.0] * 7]):
            with self.assertRaisesRegex(TypeError, "x must be a 2-dimensional float32"):
                self.kernel.run(bad)
        with self.assertRaisesRegex(ValueError, "x has 6 columns"):
            self.kernel.run(values(2, 6))
        with self.assertRaisesRegex(ValueError, "auto, cpu, gpu"):
            self.kernel.run(values(2, 7), policy="best")
        with self.assertRaises(ValueError):
            self.kernel.run(values(2, 7), policy=1.5)
        with self.assertRaises(ace.UnsupportedError):
            self.kernel.run(values(2, 7), policy="gpu")
        with self.assertRaises(ValueError):
            ace.Engine(gpu_timeout=-1.0)
        for e in (ace.UnsupportedError, ace.DeviceLostError, ace.OutOfMemoryError):
            self.assertTrue(issubclass(e, ace.EngineError) and issubclass(e, RuntimeError))

    def test_quantized_weight(self):
        data = q4k(512, 6)
        weight = ace.Weight("q4_k", 512, 6, data)
        dense = weight.dequantize()
        self.assertEqual((dense.shape, weight.nbytes, weight.format), ((6, 512), data.size, "q4_k"))
        for same in (data.tobytes(), bytearray(data.tobytes())):
            np.testing.assert_array_equal(ace.Weight("q4_k", 512, 6, same).dequantize(), dense)
        x = values(20, 512)
        for precision, limit in (("fast", 2e-2), ("exact", 3e-6)):
            engine = ace.Engine(cpu_only=True, cache=False, precision=precision)
            y, _ = engine.compile(ace.Program.matmul(weight)).run(x)
            self.assertLess(error(y, x.astype(np.float64) @ dense.T), limit)
        with self.assertRaises(ValueError):
            ace.Weight("q4_k", 512, 5, data)

    def test_builder(self):
        gate, up, down = values(8, 7), values(8, 7), values(7, 8)
        gain, x = values(7), values(11, 7)
        b = ace.ProgramBuilder(7)
        v = b.binary("mul", b.rms_norm(b.input(), 1e-6), b.constant(gain))
        g = b.unary("silu", b.matmul(v, ace.Weight.from_f32(gate)))
        h = b.binary("mul", g, b.matmul(v, ace.Weight.from_f32(up)))
        d = b.unary("scale", b.matmul(h, ace.Weight.from_f32(down)), 0.5)
        y, _ = self.engine.compile(b.finish(b.binary("add", b.input(), d))).run(x)
        n = x / np.sqrt((x**2).mean(1, keepdims=True) + 1e-6) * gain
        s = n @ gate.T
        want = x + 0.5 * ((s / (1 + np.exp(-s)) * (n @ up.T)) @ down.T)
        self.assertLess(error(y, want), 1e-5)

        b.constant([1.0, 2.0])
        with self.assertRaisesRegex(ValueError, "another ProgramBuilder"):
            b.unary("tanh", ace.ProgramBuilder(7).input())
        with self.assertRaises(TypeError):
            b.unary("scale", v)
        with self.assertRaises(TypeError):
            b.unary("tanh", v, 2.0)

    def test_sequence(self):
        kernel = self.engine.compile(attention_program())
        x = values(150, 32)
        whole = kernel.sequence()
        want, _ = kernel.extend(whole, x)
        parts = kernel.sequence()
        got = [kernel.extend(parts, p)[0] for p in (x[:131], x[131:132], x[132:])]
        self.assertLess(error(np.concatenate(got), want), 1e-5)
        self.assertEqual(len(parts), 150)
        self.assertGreater(parts.nbytes, 0)
        branch = copy.copy(parts)
        branch.truncate(131)
        self.assertEqual((len(branch), len(parts)), (131, 150))
        self.assertLess(error(kernel.extend(branch, x[131:])[0], want[131:]), 1e-5)
        with self.assertRaises(ace.EngineError):
            kernel.extend(branch, x, policy=0.5)
        with self.assertRaises(ValueError):
            self.engine.compile(attention_program()).extend(branch, x)

    def test_threads(self):
        x = values(64, 7)
        want, _ = self.kernel.run(x)
        wrong = []

        def work():
            for _ in range(50):
                if not np.array_equal(self.kernel.run(x)[0], want):
                    wrong.append(1)

        threads = [threading.Thread(target=work) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertFalse(wrong)

    @unittest.skipUnless(hasattr(os, "fork"), "no fork here")
    def test_fork(self):
        child = os.fork()
        if child == 0:
            try:
                self.kernel.run(values(2, 7))
            except RuntimeError as e:
                os._exit(0 if "fork" in str(e) else 1)
            os._exit(2)
        self.assertEqual(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]), 0)


class Gpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = ace.Engine(cache=False)
        print("\n", cls.engine, cls.engine.probe_reports, flush=True)

    def setUp(self):
        if self.engine.gpu_name is None:
            for r in self.engine.probe_reports:
                self.assertNotIn("not a probe", r.failure)
                self.assertNotIn("no probe is available", r.failure)
            self.assertNotEqual(os.environ.get("ACE_REQUIRE_GPU"), "1", "no usable GPU")
            self.skipTest("no usable GPU")

    def test_policies(self):
        dense = ace.Weight("q4_k", 512, 300, q4k(512, 300))
        kernel = self.engine.compile(ace.Program.matmul(dense))
        x = values(200, 512)
        want, _ = kernel.run(x, policy="cpu")
        for policy, rows in (("gpu", 200), (0.5, 96), (0, 0), (1, 200)):
            y, report = kernel.run(x, policy=policy)
            self.assertEqual((report.gpu_rows, report.recovered), (rows, None))
            self.assertLess(error(y, want), 2e-2)
        self.assertLessEqual(kernel.planned_gpu_rows(200), 200)
        self.assertLess(error(kernel.run(x)[0], want), 2e-2)

    def test_sequence_changes_devices(self):
        kernel = self.engine.compile(attention_program())
        x = values(60, 32)
        want, _ = kernel.extend(kernel.sequence(), x, policy="cpu")
        s = kernel.sequence()
        y = [kernel.extend(s, x[i : i + 20], policy=p)[0] for i, p in ((0, "gpu"), (20, "cpu"), (40, "gpu"))]
        self.assertLess(error(np.concatenate(y), want), 1e-3)

    def test_budget(self):
        engine = ace.Engine(cache=False, gpu_memory_budget=1)
        kernel = engine.compile(ace.Program.matmul(ace.Weight.from_f32(values(300, 300))))
        self.assertIn("out of memory", kernel.gpu_error)
        with self.assertRaises(ace.OutOfMemoryError):
            kernel.run(values(2, 300), policy="gpu")


class Package(unittest.TestCase):
    def test_never_starts_a_foreign_program(self):
        # 파이썬을 품은 앱에서 `sys.executable`을 띄우면 그 앱이 하나 더 열린다.
        for change in (
            mock.patch.object(sys, "executable", sys.executable.replace("python", "paint")),
            mock.patch.object(sys, "executable", None),
            mock.patch.object(sys, "frozen", True, create=True),
        ):
            with change:
                engine = ace.Engine(cache=False)
            self.assertIsNone(engine.gpu_name)
            self.assertIn("no probe is available", engine.probe_reports[0].failure)

    def test_probe_program(self):
        engine = ace.Engine(cache=False, probe_program="/does/not/exist")
        self.assertIn("cannot start", engine.probe_reports[0].failure)

    def test_version(self):
        self.assertEqual(ace.__version__, metadata.version("rust_adaptive_compute_engine"))

    def test_stub_matches_module(self):
        for node in ast.parse(STUB.read_text(encoding="utf-8")).body:
            if not isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                continue
            real = getattr(ace, node.name)
            if isinstance(node, ast.FunctionDef) or issubclass(real, Exception):
                continue
            listed = {f.name for f in node.body if isinstance(f, ast.FunctionDef)}
            for name in listed:
                self.assertTrue(hasattr(real, name), f"{node.name}.{name} is only in the stub")
            public = {n for n in vars(real) if not n.startswith("_")}
            self.assertLessEqual(public, listed, node.name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
