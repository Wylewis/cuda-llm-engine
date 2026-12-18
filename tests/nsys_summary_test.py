"""bench/nsys_summary.py sobre capturas inventadas, de las que se sabe cada respuesta."""

import csv
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

# Importar el script no debe dejar __pycache__ dentro del repo.
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))

import nsys_summary  # noqa: E402

CLIENT, SCHEDULER = 1, 2
PARAMS = "d_model=8 layers=1 clients=1 prompt=2 generated=2"


class Capture:
    """Una captura con las tablas de nsys que usa el resumen. Tiempos en microsegundos."""

    def __init__(self, folder):
        self.path = str(Path(folder) / "capture.sqlite")
        self.database = sqlite3.connect(self.path)
        self.database.executescript(
            """
            CREATE TABLE StringIds (id INTEGER, value TEXT);
            CREATE TABLE NVTX_EVENTS
              (start INTEGER, end INTEGER, text TEXT, textId INTEGER, globalTid INTEGER);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME
              (start INTEGER, correlationId INTEGER, globalTid INTEGER);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL
              (start INTEGER, end INTEGER, correlationId INTEGER, shortName INTEGER);
            """
        )
        self.count = 0

    def add_range(self, name, start, end, thread):
        row = (1000 * start, 1000 * end, name, None, thread)
        self.database.execute("INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, ?, ?)", row)

    def launch(self, launched, thread):
        self.count += 1
        row = (1000 * launched, self.count, thread)
        self.database.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?)", row)
        return self.count

    def add_kernel(self, name, launched, start, end, thread=SCHEDULER):
        correlation = self.launch(launched, thread)
        self.database.execute("INSERT INTO StringIds VALUES (?, ?)", (correlation, name))
        row = (1000 * start, 1000 * end, correlation, correlation)
        self.database.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?)", row)

    def add_copy(self, launched, start, end, thread=SCHEDULER):
        # nsys no crea la tabla de las copias si no hubo ninguna.
        self.database.execute(
            "CREATE TABLE IF NOT EXISTS CUPTI_ACTIVITY_KIND_MEMCPY"
            " (start INTEGER, end INTEGER, correlationId INTEGER)"
        )
        row = (1000 * start, 1000 * end, self.launch(launched, thread))
        self.database.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, ?)", row)


class NsysSummaryTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.capture = Capture(self.folder)

    def summarize(self):
        self.capture.database.commit()
        self.capture.database.close()
        values = dict.fromkeys(nsys_summary.FIELDS, "x")
        values.update(variant="engine", params=PARAMS, device="tarjeta")
        prefix = str(Path(self.folder) / "capture")
        for suffix, median in (("", "90"), ("_profiled", "100")):
            with open(f"{prefix}{suffix}.csv", "w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, nsys_summary.FIELDS)
                writer.writeheader()
                writer.writerow(dict(values, median_us=median))
        summary = nsys_summary.Summary()
        summary.capture(prefix)
        return summary

    @staticmethod
    def median(summary, phase, what):
        found = [
            float(row["median_us"])
            for row in summary.rows
            if f" phase={phase} " in row["params"] and what in row["params"].split()
        ]
        if len(found) != 1:
            raise AssertionError(f"{phase} {what}: {len(found)} filas")
        return found[0]

    def one_request(self):
        add = self.capture
        add.add_range("engine clients=1", 100, 200, CLIENT)
        add.add_range("tokenize", 101, 103, CLIENT)
        add.add_range("prefill", 110, 140, SCHEDULER)
        add.add_range("decode", 150, 190, SCHEDULER)
        add.add_range("sample", 160, 162, SCHEDULER)
        add.add_copy(111, 112, 114)
        add.add_kernel("linear", 113, 115, 135)
        add.add_kernel("linear", 151, 153, 163)
        # Este se lanza antes de que termine el otro y se pisa 3 us con el.
        add.add_kernel("sample", 161, 160, 170)

    def test_shares_of_each_phase(self):
        self.one_request()
        summary = self.summarize()
        self.assertEqual(self.median(summary, "prefill", "part=total"), 30)
        self.assertEqual(self.median(summary, "prefill", "part=kernels"), 20)
        self.assertEqual(self.median(summary, "prefill", "part=copies"), 2)
        self.assertEqual(self.median(summary, "prefill", "part=idle"), 8)
        self.assertEqual(self.median(summary, "decode", "part=kernels"), 17)
        self.assertEqual(self.median(summary, "decode", "part=copies"), 0)
        self.assertEqual(self.median(summary, "decode", "part=idle"), 23)
        self.assertEqual(self.median(summary, "total", "part=total"), 100)
        self.assertEqual(self.median(summary, "total", "part=kernels"), 37)
        self.assertEqual(self.median(summary, "decode", "kernel=linear"), 10)
        self.assertTrue(any("phase=decode kernels=2 " in row["params"] for row in summary.rows))
        self.assertEqual({row["device"] for row in summary.rows}, {"tarjeta"})

    def test_what_happens_outside_the_runs_does_not_count(self):
        self.one_request()
        self.capture.add_range("decode", 10, 60, SCHEDULER)
        self.capture.add_kernel("linear", 20, 21, 55)
        summary = self.summarize()
        self.assertEqual(self.median(summary, "decode", "part=total"), 40)
        self.assertEqual(self.median(summary, "total", "part=kernels"), 37)

    def test_a_kernel_belongs_to_the_range_that_launched_it(self):
        self.one_request()
        # Se lanza en el prefill y corre cuando el decode ya empezo.
        self.capture.add_kernel("late", 139, 151, 152)
        summary = self.summarize()
        self.assertEqual(self.median(summary, "prefill", "part=kernels"), 21)
        self.assertEqual(self.median(summary, "decode", "part=kernels"), 17)

    def test_keeps_the_times_with_and_without_the_profiler(self):
        self.one_request()
        rows = {row["params"]: row["median_us"] for row in self.summarize().rows}
        self.assertEqual(rows[f"{PARAMS} nsys=off"], "90")
        self.assertEqual(rows[f"{PARAMS} nsys=on"], "100")

    def test_refuses_a_capture_that_nsys_did_not_write(self):
        self.capture.database.close()
        for wrong in ("no-esta.sqlite", self.capture.path):
            with self.subTest(captura=wrong):
                with self.assertRaises(SystemExit):
                    nsys_summary.read_capture(str(Path(self.folder) / wrong))
        self.assertFalse((Path(self.folder) / "no-esta.sqlite").exists())

    def test_events_start_at_zero(self):
        self.one_request()
        events = [dict(zip(nsys_summary.EVENT_FIELDS, row)) for row in self.summarize().events]
        run = [(e["name"], e["start_us"], e["end_us"]) for e in events if e["view"] == "run"]
        self.assertIn(("total", "0.000", "100.000"), run)
        self.assertIn(("tokenize", "1.000", "3.000"), run)
        decode = [(e["kind"], e["name"], e["start_us"]) for e in events if e["view"] == "decode"]
        self.assertEqual(
            decode,
            [
                ("range", "decode", "0.000"),
                ("range", "sample", "10.000"),
                ("kernel", "linear", "3.000"),
                ("kernel", "sample", "10.000"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
