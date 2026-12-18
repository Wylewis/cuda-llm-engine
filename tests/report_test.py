"""El reporte sin armar el PDF: que cada capitulo cite tablas, figuras y archivos
que existen, que las tablas se puedan calcular con los CSV versionados, y que el
PDF versionado sea el de estas fuentes."""

import importlib.util
import re
import sys
import unittest
from pathlib import Path

# Importar el script no debe dejar __pycache__ dentro del repo.
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent.parent

spec = importlib.util.spec_from_file_location("report_build", ROOT / "report" / "build.py")
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)

CHAPTERS = sorted((ROOT / "report").glob("[0-9][0-9]-*.md"))


class ReportTest(unittest.TestCase):
    def test_every_table_has_whole_rows(self):
        for name, make in build.TABLES.items():
            with self.subTest(tabla=name):
                lines = make().splitlines()
                self.assertGreater(len(lines), 3)
                self.assertEqual(len({line.count("|") for line in lines}), 1)

    def test_chapters_have_no_marks_left(self):
        self.assertEqual(len(CHAPTERS), 10)
        used = set()
        for chapter in CHAPTERS:
            text = chapter.read_text(encoding="utf-8")
            used.update(re.findall(r"\{\{tabla (\w+)\}\}", text))
            with self.subTest(capitulo=chapter.name):
                self.assertNotIn("{{", build.expand(text))
        # Una tabla que nadie usa es codigo de mas.
        self.assertEqual(used, set(build.TABLES))

    def test_readme_has_the_current_scoreboard(self):
        # La tabla del README se pega a mano: tiene que ser la que dan los datos.
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn(build.table_torch(), readme)

    def test_links_and_figures_exist(self):
        for chapter in CHAPTERS:
            text = chapter.read_text(encoding="utf-8")
            for target in re.findall(r"\]\((\.\./[^)#]+)", text):
                with self.subTest(capitulo=chapter.name, archivo=target):
                    self.assertTrue((chapter.parent / target).exists())

    def test_numbers_as_written_in_spanish(self):
        self.assertEqual(build.number(1234.5), "1 234")
        self.assertEqual(build.number(0.0991, 2), "0,099")
        self.assertEqual(build.duration(715.4), "715 µs")
        self.assertEqual(build.duration(999.6), "1,00 ms")
        self.assertEqual(build.duration(23.9e6), "23,9 s")
        self.assertEqual(build.times(10.66), "10,7 veces")

    def test_versioned_pdf_comes_from_these_sources(self):
        # El PDF no se arma en las pruebas: lleva escrita la huella de sus fuentes.
        pdf = (ROOT / "report" / "report.pdf").read_bytes()
        mark = f"fuentes {build.fingerprint(build.source())}".encode()
        self.assertIn(mark, pdf, "hay que volver a armarlo: python3 report/build.py")

    def test_fingerprint_follows_the_text(self):
        text = build.source()
        self.assertEqual(build.fingerprint(text), build.fingerprint(text))
        self.assertNotEqual(build.fingerprint(text), build.fingerprint(text + "."))

    def test_only_file_links_go_to_the_repository(self):
        text = "![a](../results/x.png) y [b](../results/x.csv)"
        linked = build.link_to_repository(text)
        self.assertIn("![a](../results/x.png)", linked)
        self.assertIn(f"[b]({build.REPOSITORY}results/x.csv)", linked)


if __name__ == "__main__":
    unittest.main()
