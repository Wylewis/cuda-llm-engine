"""El codigo de terceros esta sin modificar: cada archivo de third_party/ tiene
el SHA-256 de su original. model.py es la especificacion que el motor tiene que
igualar, asi que un cambio ahi, aunque sea accidental, tiene que notarse."""

import hashlib
import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THIRD_PARTY = os.path.join(ROOT, "third_party")

# Repositorio del curso LIA-221, commit 1e1b5a4d.
EXPECTED = {
    "cuda_compat/cuda_compat.h": "1d5fa1dafacbbd1eddb42ff6e3b4f7c707ddd50268d909b6f9990a122b92cad8",
    "reference/bench_torch.py": "407320710419c003df7534466b02a2d98a7c4396355342a8550d7a9bc3ac48de",
    "reference/export.py": "b14055aaf2159b81ce2265f0c043a1683b27946ddbc56f7317a615db9a01d6eb",
    "reference/model.py": "f54dc8e6a7dee0f6c4409b9dd6998a37922042d6d2c65b1d09dbba3f2d4c8f97",
    "reference/train.py": "4f200e7323e8e35fcc2915d7e9773e7a360628bea6a4dbbf6ca87a08e8897451",
}
OWN_FILES = {"README.md"}
GENERATED = {"__pycache__", ".DS_Store"}


def files_present():
    found = set()
    for directory, subdirectories, names in os.walk(THIRD_PARTY):
        subdirectories[:] = [name for name in subdirectories if name not in GENERATED]
        for name in names:
            if name in GENERATED:
                continue
            path = os.path.relpath(os.path.join(directory, name), THIRD_PARTY)
            found.add(path.replace(os.sep, "/"))
    return found - OWN_FILES


class ThirdParty(unittest.TestCase):
    def test_every_file_is_listed(self):
        self.assertEqual(files_present(), set(EXPECTED))

    def test_files_match_their_originals(self):
        for path, expected in EXPECTED.items():
            with self.subTest(path=path):
                with open(os.path.join(THIRD_PARTY, path), "rb") as file:
                    self.assertEqual(hashlib.sha256(file.read()).hexdigest(), expected)


if __name__ == "__main__":
    unittest.main()
