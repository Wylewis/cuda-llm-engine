"""bench/roofline.py: las cuentas, contra casos que se pueden hacer a mano, y que cada
kernel de una captura se asigne a su operacion."""

import csv
import sys
import tempfile
import unittest
from pathlib import Path

# Importar los scripts no debe dejar __pycache__ dentro del repo.
sys.dont_write_bytecode = True
TESTS = Path(__file__).resolve().parent
sys.path[:0] = [str(TESTS.parent / "bench"), str(TESTS)]

import nsys_summary  # noqa: E402
import roofline  # noqa: E402
from nsys_summary_test import SCHEDULER, Capture  # noqa: E402

PREFILL = "d_model=8 layers=1 context=4 conv_width=2 vocab=16 phase=prefill rows=4"
DECODE = "d_model=8 layers=1 context=4 conv_width=2 vocab=16 phase=decode rows=2"


class CountsTest(unittest.TestCase):
    def test_linear(self):
        # Una matriz de 2 x 3 por un vector: 6 productos y 6 sumas.
        self.assertEqual(roofline.linear(1, 3, 2), (12, 4 * (6 + 3 + 2)))
        self.assertEqual(roofline.linear(1, 3, 2, adds=True), (12, 4 * (6 + 3 + 2 + 2)))

    def test_one_row_does_half_an_operation_per_byte(self):
        operations, moved = roofline.linear(1, 1024, 4096)
        self.assertAlmostEqual(operations / moved, 0.5, places=2)

    def test_attention(self):
        # Un prompt de 3 posiciones mira 1 + 2 + 3 = 6 pares.
        self.assertEqual(roofline.attention(1, 3, 3, 2), (4 * 6 * 2, 4 * (12 + 12)))
        # La cuarta, despues, mira 4.
        self.assertEqual(roofline.attention(1, 1, 4, 2), (4 * 4 * 2, 4 * (16 + 4)))

    def test_batching_does_not_help_attention(self):
        one = roofline.attention(1, 1, 64, 32)
        many = roofline.attention(16, 1, 64, 32)
        self.assertEqual(many, (16 * one[0], 16 * one[1]))


class CaptureTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.prefix = str(Path(folder.name) / "capture")
        self.capture = Capture(folder.name)
        self.now = 0

    def add_pass(self, params, microseconds):
        """Una pasada cuyos kernels duran lo que diga `microseconds` segun su nombre."""
        start = self.now
        for _, name, _ in roofline.operations_of(roofline.parse(params)):
            spent = microseconds.get(name, 1)
            self.capture.add_kernel(f"{name}_kernel", self.now + 1, self.now + 2, self.now + 2 + spent)
            self.now += 3 + spent
        self.capture.add_range(params, start, self.now, SCHEDULER)
        self.now += 10

    def rows(self, *params):
        self.capture.database.commit()
        self.capture.database.close()
        with open(f"{self.prefix}.csv", "w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, nsys_summary.FIELDS)
            writer.writeheader()
            base = dict.fromkeys(nsys_summary.FIELDS, "x")
            writer.writerow(dict(base, variant="memory_read", params="bytes=64"))
            for each in params:
                writer.writerow(dict(base, variant="pass", params=each, device="tarjeta"))
        return roofline.rows_of(self.prefix)

    def test_adds_the_time_of_every_launch(self):
        self.add_pass(PREFILL, {"linear": 10, "layer_norm": 5})
        self.add_pass(DECODE, {"linear": 20})
        rows = self.rows(PREFILL, DECODE)
        self.assertEqual(rows[0]["variant"], "memory_read")
        found = {
            (row["variant"], roofline.parse(row["params"]).get("phase")): row for row in rows[1:]
        }
        self.assertEqual(len(found), 8)
        # Cuatro por capa y la de los logits.
        self.assertEqual(float(found["linear", "prefill"]["median_us"]), 50)
        self.assertEqual(float(found["linear", "decode"]["median_us"]), 100)
        self.assertEqual(float(found["layer_norm", "prefill"]["median_us"]), 20)
        self.assertEqual(found["linear", "decode"]["device"], "tarjeta")
        params = roofline.parse(found["linear", "prefill"]["params"])
        self.assertEqual(params["launches"], 5)
        # Los pesos de una capa son 3 + 1 + 4 + 4 matrices de 8 x 8, que usan las cuatro
        # filas; los logits, solo la ultima.
        self.assertEqual(params["flops"], 2 * (4 * 12 * 64 + 8 * 16))

    def test_refuses_a_capture_with_other_kernels(self):
        self.add_pass(PREFILL, {})
        self.capture.add_kernel("otro", self.now - 11, self.now, self.now + 1)
        with self.assertRaises(SystemExit):
            self.rows(PREFILL)


if __name__ == "__main__":
    unittest.main()
