"""Pruebas de tools/split_tokens.py."""

import contextlib
import io
import os
import struct
import sys
import tempfile
import unittest

# Importar el script no debe dejar __pycache__ dentro del repo.
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import split_tokens  # noqa: E402

END = split_tokens.END_OF_TEXT


def pack(ids):
    return struct.pack(f"<{len(ids)}H", *ids)


def stories(*lengths):
    """Cuentos de esos largos, contando el fin de texto; el cuento i repite el token 300 + i."""
    ids = []
    for index, length in enumerate(lengths):
        ids += [300 + index] * (length - 1) + [END]
    return ids


def split(ids, val_fraction=0.1):
    return split_tokens.split_point(split_tokens.to_tokens(pack(ids)), val_fraction)


class ToTokens(unittest.TestCase):
    def test_reads_little_endian(self):
        self.assertEqual(list(split_tokens.to_tokens(b"\x01\x00\xff\x03")), [1, 1023])

    def test_rejects_half_a_token(self):
        with self.assertRaisesRegex(ValueError, "3 bytes no son"):
            split_tokens.to_tokens(b"\x01\x00\x02")


class SplitPoint(unittest.TestCase):
    def test_exact_fraction_when_a_story_ends_there(self):
        self.assertEqual(split(stories(*[10] * 10)), 90)

    def test_moves_forward_to_the_end_of_the_story(self):
        # El 90 % cae en el token 90, a mitad del tercer cuento, que termina en el 95.
        ids = stories(40, 40, 15, 5)
        self.assertEqual(split(ids), 95)
        self.assertEqual(ids[94], END)

    def test_validation_never_exceeds_the_fraction(self):
        for lengths in ([7, 3, 11, 2, 9, 4, 13, 5], [1] * 37, [50, 1, 1, 1], [3, 97, 4]):
            ids = stories(*lengths)
            for fraction in (0.05, 0.1, 0.25, 0.5, 0.9):
                try:
                    cut = split(ids, fraction)
                except ValueError:
                    continue
                self.assertLessEqual(len(ids) - cut, len(ids) * fraction)
                self.assertEqual(ids[cut - 1], END)
                self.assertLess(cut, len(ids))

    def test_picks_the_first_story_end_that_fits(self):
        # Con la mitad para validar, el corte es el primer fin de cuento desde el token 50.
        self.assertEqual(split(stories(30, 30, 20, 20), 0.5), 60)

    def test_zero_bytes_across_two_tokens_are_not_a_story_end(self):
        # 0x0041 seguido de 0x0100 deja dos bytes en cero seguidos sin que haya un token 0.
        ids = [0x0041, 0x0100] * 45 + [END] + [0x0041, 0x0100] * 4 + [END]
        self.assertIn(b"\x00\x00", pack(ids[:90]))
        self.assertEqual(split(ids), 91)

    def test_rejects_a_split_without_validation(self):
        with self.assertRaises(ValueError):
            split(stories(100))
        with self.assertRaises(ValueError):
            split(stories(10, 90))

    def test_rejects_text_without_story_ends(self):
        with self.assertRaises(ValueError):
            split([300] * 100)

    def test_rejects_an_empty_file(self):
        with self.assertRaises(ValueError):
            split([])

    def test_rejects_a_fraction_out_of_range(self):
        for fraction in (0, 1, -0.1, 1.5):
            with self.assertRaises(ValueError):
                split(stories(*[10] * 10), fraction)


class CommandLine(unittest.TestCase):
    def run_main(self, directory, ids, *extra):
        paths = [os.path.join(directory, name) for name in ("tokens.bin", "train.bin", "val.bin")]
        with open(paths[0], "wb") as file:
            file.write(pack(ids))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            split_tokens.main(paths + list(extra))
        parts = []
        for path in paths[1:]:
            with open(path, "rb") as file:
                parts.append(file.read())
        return parts, output.getvalue().splitlines()

    def test_writes_both_files_and_reports_them(self):
        ids = stories(40, 40, 15, 5)
        with tempfile.TemporaryDirectory() as directory:
            (train, val), lines = self.run_main(directory, ids)
        self.assertEqual(train + val, pack(ids))
        self.assertEqual(train, pack(ids[:95]))
        self.assertEqual(len(lines), 2)
        self.assertIn("train.bin: 95 tokens, 3 cuentos, sha256 ", lines[0])
        self.assertIn("val.bin: 5 tokens, 1 cuentos, sha256 ", lines[1])

    def test_val_fraction_option(self):
        with tempfile.TemporaryDirectory() as directory:
            ids = stories(30, 30, 20, 20)
            (train, val), _ = self.run_main(directory, ids, "--val-fraction", "0.5")
        self.assertEqual((len(train), len(val)), (120, 80))

    def test_reports_errors_without_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(SystemExit) as raised:
                self.run_main(directory, [300] * 100)
            self.assertIn("split_tokens: ", str(raised.exception.code))
            self.assertFalse(os.path.exists(os.path.join(directory, "train.bin")))
            with self.assertRaises(SystemExit) as raised:
                split_tokens.main([os.path.join(directory, "no_existe.bin"), "a", "b"])
            self.assertIn("no_existe.bin", str(raised.exception.code))


if __name__ == "__main__":
    unittest.main()
