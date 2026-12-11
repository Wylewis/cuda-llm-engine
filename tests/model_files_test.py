"""El modelo entrenado que esta en el repositorio es coherente: el archivo de
pesos tiene el formato y el tamano que fija la referencia, y las salidas de
referencia corresponden a ese modelo."""

import array
import json
import math
import os
import struct
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "models", "tinystories")
VAL_TOKENS = os.path.join(ROOT, "data", "val.bin")

HEADER = struct.Struct("<4sI7i")
CONFIG_KEYS = ("vocab_size", "d_model", "n_layers", "n_heads", "context", "conv_width", "window")
# La configuracion inicial del enunciado.
EXPECTED_CONFIG = {
    "vocab_size": 1024,
    "d_model": 256,
    "n_layers": 6,
    "n_heads": 4,
    "context": 256,
    "conv_width": 4,
    "window": 0,
}
PROMPT_LENGTHS = [1, 8, 32, 128, 256]
GREEDY_TOKENS = 50


def parameter_count(config):
    """Cuantos numeros guarda el archivo de pesos, tensor por tensor, en el
    orden que documenta third_party/reference/model.py."""
    d = config["d_model"]
    layer = (
        2 * d  # ln1
        + d * config["conv_width"] + d  # conv
        + 2 * d  # ln2
        + 3 * d * d + 3 * d  # qkv
        + d * d + d  # proj
        + 2 * d  # ln3
        + 4 * d * d + 4 * d  # fc1
        + 4 * d * d + d  # fc2
    )
    embeddings = config["vocab_size"] * d + config["context"] * d
    return embeddings + config["n_layers"] * layer + 2 * d


def read_weights():
    with open(os.path.join(MODEL, "weights.bin"), "rb") as file:
        data = file.read()
    magic, version, *values = HEADER.unpack_from(data)
    weights = array.array("f")
    weights.frombytes(data[HEADER.size :])
    if sys.byteorder == "big":
        weights.byteswap()
    return magic, version, dict(zip(CONFIG_KEYS, values)), weights


def read_json(name):
    with open(os.path.join(MODEL, name), encoding="utf-8") as file:
        return json.load(file)


class Weights(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.magic, cls.version, cls.config, cls.weights = read_weights()

    def test_header(self):
        self.assertEqual((self.magic, self.version), (b"TLLM", 1))
        self.assertEqual(self.config, EXPECTED_CONFIG)

    def test_size_matches_the_configuration(self):
        self.assertEqual(parameter_count(EXPECTED_CONFIG), 5077504)
        self.assertEqual(len(self.weights), parameter_count(self.config))
        size = os.path.getsize(os.path.join(MODEL, "weights.bin"))
        self.assertEqual(size, HEADER.size + 4 * parameter_count(self.config))

    def test_every_weight_is_a_reasonable_number(self):
        self.assertTrue(math.isfinite(sum(self.weights)))
        self.assertLess(max(self.weights), 100.0)
        self.assertGreater(min(self.weights), -100.0)
        self.assertGreater(sum(1 for value in self.weights if value != 0.0), len(self.weights) // 2)


class Reference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = read_json("reference.json")
        cls.entries = cls.reference["entries"]

    def test_is_from_the_same_model(self):
        self.assertEqual(self.reference["config"], read_weights()[2])
        training = read_json("config.json")
        self.assertEqual({key: training[key] for key in CONFIG_KEYS}, self.reference["config"])

    def test_prompt_lengths(self):
        self.assertEqual([len(entry["prompt"]) for entry in self.entries], PROMPT_LENGTHS)

    def test_tokens_are_in_the_vocabulary(self):
        vocab_size = self.reference["config"]["vocab_size"]
        for entry in self.entries:
            for token in entry["prompt"] + entry["greedy"]:
                self.assertTrue(0 <= token < vocab_size)

    def test_logits_cover_the_vocabulary(self):
        vocab_size = self.reference["config"]["vocab_size"]
        for entry in self.entries:
            self.assertEqual(len(entry["last_logits"]), vocab_size)
            self.assertTrue(all(math.isfinite(value) for value in entry["last_logits"]))

    def test_generation_stops_at_the_end_of_the_context(self):
        context = self.reference["config"]["context"]
        for entry in self.entries:
            expected = min(GREEDY_TOKENS, context - len(entry["prompt"]) + 1)
            self.assertEqual(len(entry["greedy"]), expected)

    def test_first_generated_token_is_the_most_likely_one(self):
        # Los logits salen del forward completo y la generacion del prefill con
        # KV cache: que coincidan dice que los dos caminos de la referencia dan lo mismo.
        for entry in self.entries:
            logits = entry["last_logits"]
            self.assertEqual(entry["greedy"][0], max(range(len(logits)), key=logits.__getitem__))

    @unittest.skipUnless(os.path.exists(VAL_TOKENS), "falta data/val.bin")
    def test_prompts_come_from_the_validation_tokens(self):
        with open(VAL_TOKENS, "rb") as file:
            tokens = array.array("H")
            tokens.frombytes(file.read())
        if sys.byteorder == "big":
            tokens.byteswap()
        data = tokens.tobytes()
        for entry in self.entries:
            needle = array.array("H", entry["prompt"]).tobytes()
            position = data.find(needle)
            while position >= 0 and position % 2 == 1:
                position = data.find(needle, position + 1)
            self.assertGreaterEqual(position, 0)


if __name__ == "__main__":
    unittest.main()
