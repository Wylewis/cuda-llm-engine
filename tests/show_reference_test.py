"""Pruebas de tools/show_reference.py."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

# Importar el script no debe dejar __pycache__ dentro del repo.
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import show_reference  # noqa: E402

MERGES = os.path.join(ROOT, "models", "tinystories", "merges.txt")


def write(directory, name, text):
    path = os.path.join(directory, name)
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        file.write(text)
    return path


class Vocabulary(unittest.TestCase):
    def test_each_merge_joins_two_earlier_tokens(self):
        vocab = show_reference.vocabulary([(97, 98), (256, 99), (257, 257)])
        self.assertEqual(len(vocab), 259)
        self.assertEqual(vocab[97], b"a")
        self.assertEqual(vocab[256:], [b"ab", b"abc", b"abcabc"])

    def test_rejects_a_merge_of_a_later_token(self):
        with self.assertRaises(ValueError):
            show_reference.vocabulary([(97, 257)])

    def test_matches_the_merges_of_the_repository(self):
        vocab = show_reference.vocabulary(show_reference.read_merges(MERGES))
        self.assertEqual(len(vocab), 1024)
        self.assertEqual(vocab[256:260], [b"e ", b"d ", b"th", b" a"])
        self.assertEqual(vocab[312], b"hey ")
        self.assertEqual(vocab[1023], b"el ")


class ReadMerges(unittest.TestCase):
    def test_reads_the_format_of_bpe_train(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write(directory, "merges.txt", "bpe 1\n2\n97 98\n256 99\n")
            self.assertEqual(show_reference.read_merges(path), [(97, 98), (256, 99)])

    def test_rejects_other_files(self):
        with tempfile.TemporaryDirectory() as directory:
            for text in ("otra cosa\n1\n97 98\n", "bpe 1\n3\n97 98\n", "bpe 1\n1\n97\n"):
                with self.assertRaises(ValueError):
                    show_reference.read_merges(write(directory, "merges.txt", text))


class Describe(unittest.TestCase):
    def test_decodes_prompt_and_continuation(self):
        vocab = show_reference.vocabulary([(97, 98)])
        reference = {"entries": [{"prompt": [256, 10], "greedy": [99, 0, 256]}]}
        self.assertEqual(
            show_reference.describe(reference, vocab),
            [
                "prompt de 2 tokens, 3 generados",
                '  prompt: "ab\\n"',
                '  sigue:  "c\\u0000ab"',
            ],
        )

    def test_a_character_cut_in_half_does_not_fail(self):
        vocab = show_reference.vocabulary([])
        accented = "\u00e9".encode()
        self.assertEqual(show_reference.quoted(decode_bytes(vocab, accented[:1])), '"\ufffd"')
        self.assertEqual(show_reference.quoted(decode_bytes(vocab, accented)), '"\u00e9"')


def decode_bytes(vocab, data):
    return show_reference.decode(list(data), vocab)


class CommandLine(unittest.TestCase):
    def test_prints_every_entry(self):
        reference = {"entries": [{"prompt": [104, 105], "greedy": [33]}] * 2}
        with tempfile.TemporaryDirectory() as directory:
            merges = write(directory, "merges.txt", "bpe 1\n0\n")
            path = write(directory, "reference.json", json.dumps(reference))
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                show_reference.main([path, merges])
        lines = output.getvalue().splitlines()
        self.assertEqual(len(lines), 6)
        self.assertEqual(lines[1], '  prompt: "hi"')
        self.assertEqual(lines[2], '  sigue:  "!"')

    def test_reports_a_token_outside_the_vocabulary(self):
        reference = {"entries": [{"prompt": [300], "greedy": []}]}
        with tempfile.TemporaryDirectory() as directory:
            merges = write(directory, "merges.txt", "bpe 1\n0\n")
            path = write(directory, "reference.json", json.dumps(reference))
            with self.assertRaises(SystemExit) as raised:
                show_reference.main([path, merges])
        self.assertIn("show_reference: ", str(raised.exception.code))


if __name__ == "__main__":
    unittest.main()
