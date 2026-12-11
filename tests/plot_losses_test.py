"""Pruebas de bench/plot_losses.py. Sin matplotlib se omiten las que dibujan."""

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
import plot_losses  # noqa: E402

HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None

LOSSES = """step,train_loss,val_loss,lr,elapsed_s,tokens_seen
250,3.4000,3.2000,0.000990,15.0,2048000
500,2.6000,2.5500,0.000950,30.0,4096000
750,2.2000,2.2500,0.000880,45.0,6144000
"""
SUMMARY = (
    "variant,steps,seed,precision,parameters,train_seconds,tokens_per_second,"
    "logged_train_loss,logged_val_loss,train_loss,val_loss,device,cuda,driver,torch,cpu\n"
    "demo,12000,7,FP32,5077504,725.5,135000,2.2,2.25,2.19,2.26,"
    "RTX 3060 Ti,12.1,596.49,2.5.1+cu121,Ryzen 7\n"
    "cpu_run,750,1,FP32,46784,12.0,2000,6.9,6.9,6.9,6.9,-,-,-,2.5.1,Ryzen 7\n"
)


def write(directory, name, text):
    path = os.path.join(directory, name)
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        file.write(text)
    return path


def run_main(arguments):
    errors = io.StringIO()
    output = io.StringIO()
    with contextlib.redirect_stderr(errors), contextlib.redirect_stdout(output):
        status = plot_losses.main(arguments)
    return status, output.getvalue(), errors.getvalue()


class ReadLosses(unittest.TestCase):
    def read(self, text):
        with tempfile.TemporaryDirectory() as directory:
            return plot_losses.read_losses(write(directory, "losses.csv", text))

    def test_reads_every_evaluation(self):
        losses = self.read(LOSSES)
        self.assertEqual([row["step"] for row in losses], [250, 500, 750])
        self.assertEqual(losses[0], {"step": 250, "train_loss": 3.4, "val_loss": 3.2})

    def test_rejects_a_file_without_evaluations(self):
        with self.assertRaisesRegex(plot.PlotError, "no tiene evaluaciones"):
            self.read("step,train_loss,val_loss\n")

    def test_rejects_missing_columns(self):
        with self.assertRaisesRegex(plot.PlotError, "val_loss"):
            self.read("step,train_loss\n250,3.4\n")

    def test_rejects_values_that_are_not_numbers(self):
        with self.assertRaisesRegex(plot.PlotError, "no son numeros"):
            self.read("step,train_loss,val_loss\n250,nada,3.2\n")
        with self.assertRaisesRegex(plot.PlotError, "no son numeros"):
            self.read("step,train_loss,val_loss\n250,3.4\n")

    def test_rejects_steps_out_of_order(self):
        with self.assertRaisesRegex(plot.PlotError, "orden creciente"):
            self.read("step,train_loss,val_loss\n500,3.4,3.2\n250,3.0,3.1\n")
        with self.assertRaisesRegex(plot.PlotError, "orden creciente"):
            self.read("step,train_loss,val_loss\n250,3.4,3.2\n250,3.0,3.1\n")

    def test_reports_a_missing_file(self):
        with self.assertRaisesRegex(plot.PlotError, "no se pudo leer"):
            plot_losses.read_losses(os.path.join(ROOT, "no_existe.csv"))


class Formatting(unittest.TestCase):
    def test_counts_get_a_thin_space_from_five_digits(self):
        self.assertEqual(plot_losses.format_count(0), "0")
        self.assertEqual(plot_losses.format_count(3000), "3000")
        self.assertEqual(plot_losses.format_count(12000.0), "12\u202f000")
        self.assertEqual(plot_losses.format_count("5852144"), "5\u202f852\u202f144")

    def test_differences_carry_their_sign(self):
        self.assertEqual(plot_losses.format_signed(0.2), "+0,2")
        self.assertEqual(plot_losses.format_signed(-0.06), "-0,06")
        self.assertEqual(plot_losses.format_signed(0), "0")

    def test_reference_option(self):
        reference = plot_losses.parse_reference("base a los 3000 pasos = 1.81")
        self.assertEqual((reference.name, reference.median), ("base a los 3000 pasos", 1.81))
        self.assertEqual(plot_losses.parse_reference("a=b=2").name, "a=b")
        for text in ("sin valor", "=1.5", "texto=abc", "texto="):
            with self.assertRaises(plot.PlotError):
                plot_losses.parse_reference(text)


class Summary(unittest.TestCase):
    def row(self, variant):
        with tempfile.TemporaryDirectory() as directory:
            return plot_losses.read_summary_row(write(directory, "summary.csv", SUMMARY), variant)

    def test_footer_has_the_options_and_the_environment(self):
        lines = plot_losses.summary_lines(self.row("demo"))
        self.assertEqual(
            lines[0],
            "demo: 12\u202f000 pasos \u00b7 semilla 7 \u00b7 FP32 \u00b7 "
            "5,08 M de par\u00e1metros \u00b7 726 s",
        )
        self.assertEqual(
            lines[1],
            "RTX 3060 Ti \u00b7 CUDA 12.1 \u00b7 driver 596.49 \u00b7 PyTorch 2.5.1+cu121 "
            "\u00b7 Ryzen 7",
        )

    def test_footer_without_a_gpu(self):
        self.assertEqual(
            plot_losses.summary_lines(self.row("cpu_run"))[1], "PyTorch 2.5.1 \u00b7 Ryzen 7"
        )

    def test_rejects_a_variant_that_is_not_there(self):
        with self.assertRaisesRegex(plot.PlotError, "otra"):
            self.row("otra")


class Series(unittest.TestCase):
    def test_one_series_per_curve_in_a_fixed_order(self):
        losses = [{"step": 250, "train_loss": 3.4, "val_loss": 3.2}]
        series = plot_losses.build_series(losses)
        self.assertEqual([entry.slot for entry in series], [0, 1])
        self.assertEqual(series[0].name, "entrenamiento")
        self.assertEqual(series[0].points[0].median, 3.4)
        self.assertEqual(series[1].points[0].median, 3.2)


class Crop(unittest.TestCase):
    LOSSES = [
        {"step": 250, "train_loss": 5.4, "val_loss": 3.7},
        {"step": 500, "train_loss": 3.2, "val_loss": 2.8},
        {"step": 750, "train_loss": 2.3, "val_loss": 2.4},
    ]

    def steps(self, y_max):
        return [row["step"] for row in plot_losses.visible_rows(self.LOSSES, y_max)]

    def test_without_a_limit_every_evaluation_is_visible(self):
        self.assertEqual(self.steps(None), [250, 500, 750])
        self.assertIsNone(plot_losses.crop_note(self.LOSSES, None))
        self.assertIsNone(plot_losses.crop_note(self.LOSSES, 6.0))

    def test_an_evaluation_is_visible_when_both_losses_fit(self):
        self.assertEqual(self.steps(3.2), [500, 750])
        self.assertEqual(self.steps(3.0), [750])
        self.assertEqual(self.steps(2.4), [750])

    def test_rejects_a_limit_below_every_evaluation(self):
        with self.assertRaisesRegex(plot.PlotError, "--ymax"):
            plot_losses.visible_rows(self.LOSSES, 2.0)

    def test_the_footer_says_how_much_was_left_out(self):
        self.assertEqual(
            plot_losses.crop_note(self.LOSSES, 3.0),
            "El eje de la p\u00e9rdida se corta en 3 y deja fuera 2 evaluaciones.",
        )
        self.assertEqual(
            plot_losses.crop_note(self.LOSSES, 3.5),
            "El eje de la p\u00e9rdida se corta en 3,5 y deja fuera 1 evaluaci\u00f3n.",
        )


class CommandLine(unittest.TestCase):
    def test_reports_errors_without_a_traceback(self):
        status, _, errors = run_main([os.path.join(ROOT, "no_existe.csv")])
        self.assertEqual(status, 1)
        self.assertTrue(errors.startswith("plot_losses.py: "))

    def test_rejects_a_bad_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write(directory, "demo.csv", LOSSES)
            status, _, errors = run_main([path, "--reference", "sin valor"])
        self.assertEqual(status, 1)
        self.assertIn("--reference", errors)

    @unittest.skipUnless(HAS_MATPLOTLIB, "falta matplotlib")
    def test_writes_the_figure_next_to_the_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write(directory, "demo.csv", LOSSES)
            summary = write(directory, "summary.csv", SUMMARY)
            arguments = [path, "--summary", summary, "--reference", "otro=2.4"]
            status, output, _ = run_main(arguments)
            figure = os.path.join(directory, "demo.png")
            self.assertEqual(status, 0)
            self.assertIn("demo.png: 3 evaluaciones", output)
            with open(figure, "rb") as file:
                first = file.read()
            self.assertEqual(first[:8], b"\x89PNG\r\n\x1a\n")
            run_main(arguments)
            with open(figure, "rb") as file:
                self.assertEqual(file.read(), first)

    @unittest.skipUnless(HAS_MATPLOTLIB, "falta matplotlib")
    def test_cropped_axis(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write(directory, "demo.csv", LOSSES)
            status, _, _ = run_main([path, "--ymax", "2.8"])
            self.assertEqual(status, 0)
            self.assertTrue(os.path.getsize(os.path.join(directory, "demo.png")) > 0)
            status, _, errors = run_main([path, "--ymax", "1.0"])
            self.assertEqual(status, 1)
            self.assertIn("--ymax", errors)

    @unittest.skipUnless(HAS_MATPLOTLIB, "falta matplotlib")
    def test_draws_a_single_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write(directory, "uno.csv", "step,train_loss,val_loss\n250,3.4,3.2\n")
            out = os.path.join(directory, "figura.png")
            status, _, _ = run_main([path, "--out", out, "--title", "Una sola"])
            self.assertEqual(status, 0)
            self.assertTrue(os.path.getsize(out) > 0)


if __name__ == "__main__":
    unittest.main()
