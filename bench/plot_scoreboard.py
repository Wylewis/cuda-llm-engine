"""La tabla de escenarios contra PyTorch como figura: quien gana y por cuanto.

    python3 bench/plot_scoreboard.py --out results/rtx3060ti/scoreboard.png
    python3 bench/plot_scoreboard.py --maquina colab_t4 --out results/colab_t4/scoreboard.png

Cada barra es el tiempo de PyTorch, tal cual o compilado, el mas rapido de los
dos, dividido por el del motor. Los datos y los casos son los de
report/build.py. Necesita matplotlib.
"""

import argparse
import importlib.util
import math
import sys
from pathlib import Path

# Importar los scripts no debe dejar __pycache__ dentro del repo.
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))

import plot  # noqa: E402

spec = importlib.util.spec_from_file_location("report_build", ROOT / "report" / "build.py")
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)

ENGINE_COLOR, TORCH_COLOR = plot.SERIES_COLORS[0], plot.SERIES_COLORS[1]
ROW_HEIGHT = 0.31


def ratios():
    """(rotulo, veces): mas de 1, gana el motor; menos de 1, PyTorch."""
    rows = []
    for row in build.scoreboard():
        fastest = min(row["torch"], row["compiled"] or math.inf)
        label = f"{row['scenario']}  {row['name']}, {row['size']}"
        rows.append((label, fastest / row["engine"]))
    return rows


def environment():
    path = ROOT / "results" / build.MACHINE / "scoreboard.csv"
    row = plot.read_rows(str(path))[0]
    return f"{row['device']} · CUDA {row['cuda']} · driver {row['driver']} · {row['cpu']}"


def draw(rows, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.rc_context(plot.STYLE):
        height = 1.72 + ROW_HEIGHT * len(rows)
        fig = plt.figure(figsize=(plot.FIGURE_WIDTH, height), dpi=200)
        left, right = 0.46, 0.965
        ax = fig.add_axes((left, 0.8 / height, right - left, ROW_HEIGHT * len(rows) / height))
        ax.set_ylim(-0.6, len(rows) - 0.4)
        for index, (label, ratio) in enumerate(rows):
            color = ENGINE_COLOR if ratio >= 1 else TORCH_COLOR
            ax.barh(index, math.log2(ratio), height=0.62, color=color, zorder=2)
            times = plot.format_number(max(ratio, 1 / ratio), 2) + "×"
            ax.annotate(
                times,
                (math.log2(ratio), index),
                xytext=(4 if ratio >= 1 else -4, 0),
                textcoords="offset points",
                ha="left" if ratio >= 1 else "right",
                va="center",
                fontsize=8,
                color=plot.INK,
            )
        ax.set_yticks(range(len(rows)), [label for label, _ in rows], fontsize=8)
        ax.invert_yaxis()
        ticks = (-3, -2, -1, 0, 1, 2, 3, 4)
        ax.set_xticks(ticks, ["igual" if t == 0 else f"{2 ** abs(t)}×" for t in ticks], fontsize=8)
        ax.set_xlim(-3.2, 5.2)
        ax.axvline(0, color=plot.INK_SECONDARY, linewidth=1, zorder=3)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        for side in ("left", "right", "top"):
            ax.spines[side].set_visible(False)

        def at(inches):
            return 1 - inches / height

        fig.text(
            0.04,
            at(0.32),
            "Cuántas veces más rápido, en cada escenario",
            fontsize=11.5,
            fontweight="bold",
            color=plot.INK,
        )
        for x, color, name in ((0.04, TORCH_COLOR, "PyTorch"), (0.17, ENGINE_COLOR, "Este motor")):
            fig.text(x, at(0.66), "■", color=color, fontsize=10)
            fig.text(x + 0.025, at(0.66), name, color=plot.INK, fontsize=9)
        fig.text(
            0.04,
            0.16 / height,
            "Medianas. PyTorch 2.5.1, el más rápido entre tal cual y compilado. "
            "S6 es tokenizers, en la CPU.\n" + environment(),
            fontsize=7.5,
            color=plot.INK_SECONDARY,
            linespacing=1.5,
        )
        fig.savefig(out)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--maquina", default=build.MACHINE, help="la carpeta de results/")
    options = parser.parse_args()
    build.MACHINE = options.maquina
    rows = ratios()
    draw(rows, options.out)
    print(f"{options.out}: {len(rows)} casos")


if __name__ == "__main__":
    main()
