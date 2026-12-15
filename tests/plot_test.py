"""Pruebas de bench/plot.py. Sin matplotlib se omite solo la que dibuja."""

import contextlib
import importlib.util
import io
import os
import sys
import tempfile
import unittest

# Importar el script no debe dejar __pycache__ dentro del repo.
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bench"))

import plot  # noqa: E402

RESULTS = os.path.join(ROOT, "results", "rtx3060ti", "launch_overhead.csv")
HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None


def row(variant, params, median, spread=0.1, **overrides):
    """Una fila del CSV con cuartiles a `spread` de la mediana."""
    values = {
        "benchmark": "demo",
        "variant": variant,
        "params": params,
        "runs": "20",
        "q1_us": str(median * (1 - spread)),
        "median_us": str(median),
        "q3_us": str(median * (1 + spread)),
        "backend": "GPU (nvcc)",
        "device": "RTX 3060 Ti",
        "cuda": "12.1",
        "driver": "596.49",
        "cpu": "Ryzen 7",
        "threads": "16",
        "compiler": "g++ 10.5.0",
        "build": "Release",
    }
    values.update(overrides)
    return values


def sample_rows():
    return [
        row("floor", "-", 8.0),
        row("cpu", "n=1024", 1.0),
        row("gpu", "n=1024", 8.0),
        row("cpu", "n=4096", 4.0),
        row("gpu", "n=4096", 2.0),
    ]


class ParseParamsTest(unittest.TestCase):
    def test_pairs(self):
        self.assertEqual(plot.parse_params("n=1024"), {"n": "1024"})
        self.assertEqual(plot.parse_params("n=8 threads=4"), {"n": "8", "threads": "4"})

    def test_no_params(self):
        self.assertEqual(plot.parse_params("-"), {})
        self.assertEqual(plot.parse_params(""), {})

    def test_rejects_what_is_not_a_pair(self):
        for text in ("n", "n=", "=4", "n=8 rapido"):
            with self.assertRaises(plot.PlotError):
                plot.parse_params(text)


class BuildTableTest(unittest.TestCase):
    def test_groups_series_and_references(self):
        table = plot.build_table(sample_rows())

        self.assertEqual(table.benchmark, "demo")
        self.assertEqual(table.x_key, "n")
        self.assertEqual([entry.name for entry in table.series], ["cpu", "gpu"])
        self.assertEqual([entry.slot for entry in table.series], [0, 1])
        self.assertEqual([point.x for point in table.series[0].points], [1024, 4096])
        self.assertEqual(table.series[1].points[1].median, 2.0)
        # Una variante sin el parametro del eje no es una serie: es una referencia.
        self.assertEqual([(ref.name, ref.median) for ref in table.references], [("floor", 8.0)])
        self.assertEqual(table.runs, [20])
        self.assertEqual(table.environment["device"], "RTX 3060 Ti")

    def test_points_are_sorted_by_x(self):
        rows = [row("cpu", "n=4096", 4.0), row("cpu", "n=1024", 1.0)]
        table = plot.build_table(rows)
        self.assertEqual([point.x for point in table.series[0].points], [1024, 4096])

    def test_other_params_split_a_variant_into_series(self):
        rows = [
            row("cpu_mt", "n=1024 threads=2", 3.0),
            row("cpu_mt", "n=1024 threads=8", 1.0),
            row("cpu_mt", "n=4096 threads=2", 9.0),
            row("cpu_mt", "n=4096 threads=8", 3.0),
        ]

        with self.assertRaises(plot.PlotError):
            plot.build_table(rows)  # dos parametros: hay que elegir el eje

        by_size = plot.build_table(rows, "n")
        self.assertEqual(
            [entry.name for entry in by_size.series], ["cpu_mt threads=2", "cpu_mt threads=8"]
        )
        by_threads = plot.build_table(rows, "threads")
        self.assertEqual(
            [entry.name for entry in by_threads.series], ["cpu_mt n=1024", "cpu_mt n=4096"]
        )
        self.assertEqual([point.x for point in by_threads.series[0].points], [2, 8])

    def test_rejects_data_it_cannot_plot(self):
        bad = [
            [row("cpu", "-", 1.0)],  # sin eje
            sample_rows() + [row("cpu", "n=1024", 1.0, benchmark="otro")],
            sample_rows() + [row("cpu", "n=8192", 1.0, driver="600.00")],
            sample_rows() + [row("cpu", "n=1024", 2.0)],  # x repetido
            [row("cpu", "n=chico", 1.0)],
            [row("cpu", "n=1024", 1.0, q1_us="0")],
            [row("cpu", "n=1024", 1.0, q1_us="2.0")],  # q1 mayor que la mediana
        ]
        for rows in bad:
            with self.assertRaises(plot.PlotError):
                plot.build_table(rows)
        with self.assertRaises(plot.PlotError):
            plot.build_table(sample_rows(), "threads")


class SelectionTest(unittest.TestCase):
    def test_filtering_does_not_repaint(self):
        rows = [row(name, "n=1024", 1.0) for name in ("a", "b", "c")]
        table = plot.build_table(rows)

        chosen = plot.select_series(table, ["c", "a"])

        self.assertEqual([entry.name for entry in chosen.series], ["a", "c"])
        self.assertEqual(plot.palette_slots(chosen.series), {"a": 0, "c": 2})
        with self.assertRaises(plot.PlotError):
            plot.select_series(table, ["a", "z"])

    def test_references_are_selected_like_series(self):
        table = plot.build_table(sample_rows())
        self.assertEqual([ref.name for ref in table.references], ["floor"])

        only_series = plot.select_series(table, ["cpu"])
        self.assertEqual([entry.name for entry in only_series.series], ["cpu"])
        self.assertEqual(only_series.references, [])

        with_floor = plot.select_series(table, ["gpu", "floor"])
        self.assertEqual([entry.name for entry in with_floor.series], ["gpu"])
        self.assertEqual([ref.name for ref in with_floor.references], ["floor"])

        with self.assertRaises(plot.PlotError):
            plot.select_series(table, ["cpu", "tpu"])

    def test_palette_is_never_cycled(self):
        rows = [row(f"v{index}", "n=1024", 1.0) for index in range(10)]
        table = plot.build_table(rows)

        with self.assertRaises(plot.PlotError):
            plot.palette_slots(table.series)
        # Con mas series en el archivo que colores, se reparten entre las elegidas.
        chosen = plot.select_series(table, ["v8", "v9"])
        self.assertEqual(plot.palette_slots(chosen.series), {"v8": 0, "v9": 1})

    def test_paired_tables_have_as_many_markers_as_colors(self):
        self.assertEqual(len(plot.SERIES_MARKERS), len(plot.SERIES_COLORS))
        self.assertEqual(len(set(plot.SERIES_MARKERS)), len(plot.SERIES_MARKERS))


class LegendTest(unittest.TestCase):
    def test_short_names_use_every_column(self):
        self.assertEqual(plot.legend_columns(["cpu_seq", "gpu_kernel", "gpu_end_to_end"]), 4)
        self.assertEqual(plot.legend_columns(["a"]), 4)

    def test_long_names_take_fewer_columns(self):
        names = ["cpu_seq kernel=linear_proj", "cpu_seq kernel=gelu"]
        self.assertEqual(plot.legend_columns(names), 3)
        self.assertEqual(plot.legend_columns(["x" * 60]), 1)
        self.assertEqual(plot.legend_columns(["x" * 500]), 1)


class SpeedupTest(unittest.TestCase):
    def test_ratio_against_the_baseline(self):
        table = plot.speedup_table(plot.build_table(sample_rows()), "cpu")

        self.assertEqual([entry.name for entry in table.series], ["gpu"])
        self.assertEqual(table.series[0].slot, 1)  # conserva su color
        self.assertEqual(table.references, [])
        first, second = table.series[0].points
        self.assertAlmostEqual(first.median, 1.0 / 8.0)
        self.assertAlmostEqual(second.median, 4.0 / 2.0)
        # Banda: cuartiles opuestos de las dos series.
        self.assertAlmostEqual(second.low, 3.6 / 2.2)
        self.assertAlmostEqual(second.high, 4.4 / 1.8)

    def test_only_shared_sizes_are_compared(self):
        rows = sample_rows() + [row("gpu", "n=8192", 3.0)]
        table = plot.speedup_table(plot.build_table(rows), "cpu")
        self.assertEqual([point.x for point in table.series[0].points], [1024, 4096])

    def test_needs_a_known_baseline_and_something_to_compare(self):
        table = plot.build_table(sample_rows())
        with self.assertRaises(plot.PlotError):
            plot.speedup_table(table, "tpu")
        with self.assertRaises(plot.PlotError):
            plot.speedup_table(plot.select_series(table, ["cpu"]), "cpu")


class ScalingTest(unittest.TestCase):
    def rows(self):
        return [
            row("split", "threads=1", 8.0),
            row("split", "threads=2", 4.0),
            row("split", "threads=4", 16.0),
            row("whole", "threads=1", 3.0),
            row("whole", "threads=4", 1.0),
        ]

    def test_ratio_against_its_own_first_point(self):
        table = plot.scaling_table(plot.build_table(self.rows()))
        split, whole = table.series
        self.assertEqual([point.median for point in split.points], [1.0, 2.0, 0.5])
        self.assertEqual([point.x for point in whole.points], [1.0, 4.0])
        self.assertAlmostEqual(whole.points[1].median, 3.0)
        # La banda sale de cuartiles opuestos, tambien en el primer punto.
        self.assertAlmostEqual(split.points[0].low, 0.9 / 1.1)
        self.assertAlmostEqual(split.points[1].high, 8.0 * 1.1 / (4.0 * 0.9))

    def test_series_must_start_at_the_same_point(self):
        rows = self.rows() + [row("late", "threads=2", 1.0), row("late", "threads=4", 1.0)]
        with self.assertRaises(plot.PlotError):
            plot.scaling_table(plot.build_table(rows))


class FormatTest(unittest.TestCase):
    def test_number(self):
        self.assertEqual(plot.format_number(23.21), "23,2")
        self.assertEqual(plot.format_number(0.4803), "0,48")
        self.assertEqual(plot.format_number(0.001), "0,001")
        self.assertEqual(plot.format_number(10.0), "10")
        self.assertEqual(plot.format_number(999.96), "1000")
        self.assertEqual(plot.format_number(0), "0")

    def test_time_picks_the_unit(self):
        self.assertEqual(plot.format_time(0.1322), "132 ns")
        self.assertEqual(plot.format_time(8.4736), "8,47 µs")
        self.assertEqual(plot.format_time(1318.2), "1,32 ms")
        self.assertEqual(plot.format_time(23610.4), "23,6 ms")
        self.assertEqual(plot.format_time(2.5e6), "2,5 s")
        # La unidad se elige despues de redondear: 999,96 us es 1 ms.
        self.assertEqual(plot.format_time(999.96), "1 ms")
        self.assertEqual(plot.format_time(0.1), "100 ns")
        self.assertEqual(plot.format_time(0), "0")

    def test_ratio(self):
        self.assertEqual(plot.format_ratio(23.21), "23,2×")
        self.assertEqual(plot.format_ratio(1), "1×")

    def test_log_base(self):
        self.assertEqual(plot.log_base([1024, 4096, 1 << 24], 64), 2)
        self.assertEqual(plot.log_base([100, 5000, 250000], 64), 10)
        self.assertIsNone(plot.log_base([1, 2, 4, 8, 16], 64))  # rango corto: lineal
        self.assertIsNone(plot.log_base([0, 10, 1000], 64))

    def test_environment_lines(self):
        environment = plot.build_table(sample_rows()).environment
        self.assertEqual(
            plot.environment_lines(environment),
            [
                "RTX 3060 Ti · CUDA 12.1 · driver 596.49 · Ryzen 7 (16 hilos)",
                "g++ 10.5.0 · Release",
            ],
        )
        # La emulacion no tiene driver ni version de CUDA que reportar.
        environment.update(device="CPU emulation", cuda="-", driver="-")
        self.assertEqual(
            plot.environment_lines(environment),
            ["CPU emulation · Ryzen 7 (16 hilos)", "g++ 10.5.0 · Release"],
        )

    def test_power_of_two_ticks_start_at_the_first_size(self):
        sizes = [float(1 << exponent) for exponent in range(10, 25)]
        self.assertEqual(
            plot.power_of_two_ticks(sizes), [float(1 << e) for e in range(10, 25, 2)]
        )
        self.assertEqual(plot.power_of_two_ticks([1024.0, 2048.0, 4096.0]), [1024, 2048, 4096])

    def test_spread_labels_keeps_what_does_not_collide(self):
        self.assertEqual(plot.spread_labels([0.0, 20.0, 45.0], 11.0), [0.0, 20.0, 45.0])
        self.assertEqual(plot.spread_labels([], 11.0), [])

    def test_spread_labels_centers_a_group_that_collides(self):
        # Dos rotulos a 2 de distancia quedan a 11, repartidos a los dos lados.
        self.assertEqual(plot.spread_labels([10.0, 12.0], 11.0), [5.5, 16.5])
        self.assertEqual(plot.spread_labels([0.0, 1.0, 2.0], 10.0), [-9.0, 1.0, 11.0])
        # El que no choca no se mueve.
        self.assertEqual(plot.spread_labels([10.0, 12.0, 60.0], 11.0), [5.5, 16.5, 60.0])

    def test_spread_labels_never_leaves_less_than_the_gap(self):
        placed = plot.spread_labels([0.0, 12.0, 13.0, 14.0], 11.0)
        for lower, upper in zip(placed, placed[1:]):
            self.assertGreaterEqual(upper - lower, 11.0 - 1e-9)

    def test_default_output_sits_next_to_the_csv(self):
        self.assertEqual(plot.default_output("results/pc/demo.csv", "time"), "results/pc/demo.png")
        self.assertEqual(
            plot.default_output("results/pc/demo.csv", "speedup"), "results/pc/demo_speedup.png"
        )
        self.assertEqual(
            plot.default_output("results/pc/demo.csv", "scaling"), "results/pc/demo_scaling.png"
        )


class ResultsTest(unittest.TestCase):
    def test_reads_the_measurements_in_the_repo(self):
        table = plot.build_table(plot.read_rows(RESULTS))

        self.assertEqual(table.benchmark, "launch_overhead")
        self.assertEqual(table.x_key, "n")
        self.assertEqual(
            [entry.name for entry in table.series], ["cpu_seq", "gpu_kernel", "gpu_end_to_end"]
        )
        for entry in table.series:
            self.assertEqual(len(entry.points), 15)
            self.assertEqual(entry.points[0].x, 1 << 10)
            self.assertEqual(entry.points[-1].x, 1 << 24)
        self.assertEqual([ref.name for ref in table.references], ["gpu_empty_launch"])


class MainTest(unittest.TestCase):
    def run_main(self, *arguments):
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors), contextlib.redirect_stdout(io.StringIO()):
            status = plot.main(list(arguments))
        return status, errors.getvalue()

    def test_problems_are_reported_without_a_traceback(self):
        status, errors = self.run_main("no_existe.csv")
        self.assertEqual(status, 1)
        self.assertIn("no_existe.csv", errors)

        status, errors = self.run_main(RESULTS, "--view", "speedup")
        self.assertEqual(status, 1)
        self.assertIn("--baseline", errors)

        status, errors = self.run_main(RESULTS, "--series", "cpu_seq,tpu")
        self.assertEqual(status, 1)
        self.assertIn("tpu", errors)

    @unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib no esta instalado")
    def test_writes_every_view(self):
        with tempfile.TemporaryDirectory() as directory:
            time_path = os.path.join(directory, "figuras", "time.png")
            speedup_path = os.path.join(directory, "speedup.png")
            scaling_path = os.path.join(directory, "scaling.png")

            status, errors = self.run_main(RESULTS, "--out", time_path, "--title", "Prueba")
            self.assertEqual((status, errors), (0, ""))
            status, errors = self.run_main(
                RESULTS, "--view", "speedup", "--baseline", "cpu_seq", "--out", speedup_path
            )
            self.assertEqual((status, errors), (0, ""))
            status, errors = self.run_main(RESULTS, "--view", "scaling", "--out", scaling_path)
            self.assertEqual((status, errors), (0, ""))

            for path in (time_path, speedup_path, scaling_path):
                with open(path, "rb") as file:
                    self.assertEqual(file.read(8), b"\x89PNG\r\n\x1a\n")
                self.assertGreater(os.path.getsize(path), 10000)

    @unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib no esta instalado")
    def test_same_data_gives_the_same_file(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [os.path.join(directory, name) for name in ("a.png", "b.png")]
            for path in paths:
                self.assertEqual(self.run_main(RESULTS, "--out", path)[0], 0)
            with open(paths[0], "rb") as first, open(paths[1], "rb") as second:
                self.assertEqual(first.read(), second.read())


if __name__ == "__main__":
    unittest.main()
