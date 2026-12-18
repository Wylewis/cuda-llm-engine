"""tools/weights_to_torch.py: el modelo que arma da las salidas de referencia de PyTorch.
Sin PyTorch se omite."""

import importlib.util
import json
import os
import sys
import tempfile
import unittest

# Importar el script no debe dejar __pycache__ dentro del repo.
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import weights_to_torch  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None
MODELS = [os.path.join(ROOT, "tests", "fixtures", name) for name in ("narrow", "window", "wide_conv")]
MODELS.append(os.path.join(ROOT, "models", "tinystories"))


@unittest.skipUnless(HAS_TORCH, "necesita PyTorch")
class WeightsToTorch(unittest.TestCase):
    def test_gives_the_reference_outputs(self):
        import torch

        for folder in MODELS:
            model = weights_to_torch.read_model(os.path.join(folder, "weights.bin"))
            with open(os.path.join(folder, "reference.json"), encoding="utf-8") as file:
                reference = json.load(file)
            self.assertEqual(model.cfg.to_dict(), reference["config"])
            for entry in reference["entries"]:
                with self.subTest(modelo=os.path.basename(folder), largo=len(entry["prompt"])):
                    prompt = torch.tensor([entry["prompt"]])
                    with torch.no_grad():
                        logits, _ = model(prompt)
                        greedy = model.generate_greedy(prompt, len(entry["greedy"]))
                    expected = torch.tensor(entry["last_logits"])
                    self.assertLess((logits[0, -1] - expected).abs().max().item(), 1e-4)
                    self.assertEqual(greedy[0].tolist(), entry["greedy"])

    def test_writes_what_bench_torch_reads(self):
        import torch

        with tempfile.TemporaryDirectory() as folder:
            out = os.path.join(folder, "sub", "model.pt")
            sys.argv = ["weights_to_torch.py", MODELS[0], out]
            weights_to_torch.main()
            saved = torch.load(out, map_location="cpu")
        self.assertEqual(set(saved), {"config", "model"})
        self.assertIn("tok_emb.weight", saved["model"])

    def test_rejects_a_truncated_file(self):
        with open(os.path.join(MODELS[0], "weights.bin"), "rb") as file:
            data = file.read()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "weights.bin")
            for wrong in (data[:-4], data + b"\0\0\0\0", b"XXXX" + data[4:]):
                with open(path, "wb") as file:
                    file.write(wrong)
                with self.assertRaises(ValueError):
                    weights_to_torch.read_model(path)


if __name__ == "__main__":
    unittest.main()
