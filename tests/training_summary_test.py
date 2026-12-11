"""Pruebas de bench/training_summary.py. Sin PyTorch se omite la que evalua un modelo."""

import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest

# Importar el script no debe dejar __pycache__ dentro del repo.
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bench"))

import training_summary  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None

LOSSES = """step,train_loss,val_loss,lr,elapsed_s,tokens_seen
250,3.4000,3.2000,0.000990,16.0,2048000
500,2.6000,2.5500,0.000100,32.0,4096000
"""


def write_run(directory, name="demo", steps=500, amp=False, device="cuda", losses=LOSSES):
    run_dir = os.path.join(directory, name)
    os.makedirs(run_dir)
    options = {"steps": steps, "seed": 7, "amp": amp, "device": device}
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as file:
        json.dump({"vocab_size": 1024, "train_args": options}, file)
    with open(os.path.join(run_dir, "losses.csv"), "w", encoding="utf-8", newline="\n") as file:
        file.write(losses)
    return run_dir


class ReadRun(unittest.TestCase):
    def test_reads_options_time_and_last_losses(self):
        with tempfile.TemporaryDirectory() as directory:
            row = training_summary.read_run(write_run(directory))
        self.assertEqual(
            row,
            {
                "variant": "demo",
                "steps": 500,
                "seed": 7,
                "precision": "FP32",
                "train_seconds": "32.0",
                "tokens_per_second": "128000",
                "logged_train_loss": "2.6000",
                "logged_val_loss": "2.5500",
            },
        )

    def test_variant_is_the_folder_name(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = write_run(directory, name="long_s1337")
            self.assertEqual(training_summary.read_run(run_dir + os.sep)["variant"], "long_s1337")

    def test_precision_is_fp16_only_with_amp_on_a_gpu(self):
        with tempfile.TemporaryDirectory() as directory:
            on_gpu = training_summary.read_run(write_run(directory, "a", amp=True))
            on_cpu = training_summary.read_run(write_run(directory, "b", amp=True, device="cpu"))
        self.assertEqual((on_gpu["precision"], on_cpu["precision"]), ("FP16", "FP32"))

    def test_rejects_a_training_that_did_not_finish(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(training_summary.SummaryError, "750 pasos"):
                training_summary.read_run(write_run(directory, steps=750))
            header = LOSSES.splitlines()[0] + "\n"
            with self.assertRaises(training_summary.SummaryError):
                training_summary.read_run(write_run(directory, "vacio", losses=header))

    def test_rejects_a_folder_without_a_training(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(training_summary.SummaryError):
                training_summary.read_run(os.path.join(directory, "no_existe"))


class Windows(unittest.TestCase):
    def test_each_window_needs_the_token_that_follows_it(self):
        self.assertEqual(training_summary.window_count(0, 256), 0)
        self.assertEqual(training_summary.window_count(256, 256), 0)
        self.assertEqual(training_summary.window_count(257, 256), 1)
        self.assertEqual(training_summary.window_count(512, 256), 1)
        self.assertEqual(training_summary.window_count(513, 256), 2)
        self.assertEqual(training_summary.window_count(650137, 256), 2539)


class CommandLine(unittest.TestCase):
    def test_reports_a_missing_run_without_a_traceback(self):
        errors = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            arguments = [os.path.join(directory, "no_existe"), "--train", "a", "--val", "b"]
            arguments += ["--csv", os.path.join(directory, "summary.csv")]
            with contextlib.redirect_stderr(errors):
                status = training_summary.main(arguments)
            self.assertFalse(os.path.exists(os.path.join(directory, "summary.csv")))
        self.assertEqual(status, 1)
        self.assertTrue(errors.getvalue().startswith("training_summary.py: "))


@unittest.skipUnless(HAS_TORCH, "falta PyTorch")
class FileLoss(unittest.TestCase):
    def test_matches_the_loss_of_the_reference_model_on_the_same_windows(self):
        import torch

        sys.path.insert(0, training_summary.REFERENCE)
        from model import Config, TinyLLM

        torch.manual_seed(0)
        model = TinyLLM(Config(vocab_size=50, d_model=16, n_layers=1, n_heads=2, context=8)).eval()
        tokens = torch.randint(0, 50, (8 * 5 + 4,))
        with torch.no_grad():
            _, expected = model(tokens[:40].view(5, 8), tokens[1:41].view(5, 8))
        for batch in (1, 2, 64):
            measured = training_summary.file_loss(model, tokens, "cpu", batch=batch)
            self.assertAlmostEqual(measured, expected.item(), places=5)

    def test_rejects_a_file_shorter_than_one_window(self):
        import torch

        sys.path.insert(0, training_summary.REFERENCE)
        from model import Config, TinyLLM

        model = TinyLLM(Config(vocab_size=50, d_model=16, n_layers=1, n_heads=2, context=8))
        with self.assertRaises(training_summary.SummaryError):
            training_summary.file_loss(model, torch.zeros(8, dtype=torch.long), "cpu")


if __name__ == "__main__":
    unittest.main()
