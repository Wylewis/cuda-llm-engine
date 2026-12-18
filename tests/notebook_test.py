"""notebooks/colab.ipynb sin ejecutarlo: que sea un cuaderno valido, sin salidas
guardadas, y que cada archivo del repositorio que nombra exista."""

import json
import re
import sys
import unittest
from pathlib import Path

# Importar los scripts no debe dejar __pycache__ dentro del repo.
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "notebooks" / "colab.ipynb"
# Lo que se crea al correrlo, que no esta en el repositorio.
MADE = ("build/", "build-cuda/", "data/", "export/", "results/", "report/report.pdf")
# Una ruta con al menos una carpeta y extension, que no sea parte de otra ni de una variable.
FILE = r"(?<![\w$/.])(?:\./)?((?:[\w-]+/)+[\w.-]+\.\w+|run_all_tests\.sh)"


class NotebookTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(NOTEBOOK, encoding="utf-8") as file:
            cls.notebook = json.load(file)
        cls.code = ["".join(c["source"]) for c in cls.notebook["cells"] if c["cell_type"] == "code"]

    def test_is_a_clean_notebook(self):
        self.assertEqual(self.notebook["nbformat"], 4)
        self.assertEqual(self.notebook["metadata"]["accelerator"], "GPU")
        for cell in self.notebook["cells"]:
            self.assertIn(cell["cell_type"], ("markdown", "code"))
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])
                self.assertIsNone(cell["execution_count"])

    def test_python_cells_compile(self):
        for source in self.code:
            # Las lineas de consola y las ordenes de IPython no son Python.
            kept = [
                re.sub(r"^(\s*)[!%].*$", r"\1pass", line) for line in source.split("\n")
            ]
            with self.subTest(celda=source[:40]):
                compile("\n".join(kept), "celda", "exec")

    def test_names_files_that_exist(self):
        paths = set()
        for source in self.code:
            paths.update(re.findall(FILE, source))
        paths = {path for path in paths if not path.startswith(MADE)}
        self.assertGreater(len(paths), 6)
        for path in sorted(paths):
            with self.subTest(archivo=path):
                self.assertTrue((ROOT / path).exists())

    def test_clones_this_repository(self):
        text = "\n".join(self.code)
        self.assertIn('REPO = "https://github.com/Wylewis/cuda-llm-engine.git"', text)
        self.assertIn("./bench/run_all.sh $MAQUINA", text)

    def test_run_all_calls_benchmarks_that_exist(self):
        script = (ROOT / "bench" / "run_all.sh").read_text(encoding="utf-8")
        cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        names = set(re.findall(r'"\$build/(\w+)"', script))
        self.assertGreater(len(names), 20)
        for name in sorted(names):
            with self.subTest(programa=name):
                self.assertRegex(cmake, rf"\b{name}\b")
        for path in re.findall(r"(?:python3 |\./)((?:bench|tools)/[\w.]+)", script):
            with self.subTest(archivo=path):
                self.assertTrue((ROOT / path).exists())


if __name__ == "__main__":
    unittest.main()
