"""Las curvas de cruce de cada kernel: la mejor CPU contra la GPU, con copias y sin.

    python3 bench/plot_crossover.py results/rtx3060ti/gpu_crossover.csv

Deja una figura por modelo al lado del CSV, que escribe gpu_crossover_bench: un panel
por operacion, todos con los mismos ejes. Necesita matplotlib.
"""

import argparse
import sys
from pathlib import Path

# Importar los scripts no debe dejar __pycache__ dentro del repo.
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import plot  # noqa: E402

OPERATIONS = (
    ("linear_qkv", "Lineal: consultas, claves y valores"),
    ("linear_proj", "Lineal: salida de la atención"),
    ("linear_fc1", "Lineal que abre el MLP, con GELU"),
    ("linear_fc2", "Lineal que cierra el MLP"),
    ("linear_logits", "Lineal: logits"),
    ("attention", "Atención"),
    ("layer_norm", "LayerNorm"),
    ("causal_conv", "Convolución"),
    ("embed", "Embeddings"),
)
SERIES = (
    ("cpu", "La mejor CPU"),
    ("gpu_opt", "GPU, solo el kernel"),
    ("gpu_opt_e2e", "GPU, con sus copias"),
)
MODELS = ((256, "entrenado", "gpu_crossover.png"), (1024, "grande", "gpu_crossover_big.png"))
COLUMNS = 3


def read_times(path):
    """{(modelo, operacion, serie): {filas: us}}. La CPU es la mas rapida de sus formas."""
    times = {}
    for row in plot.read_rows(path):
        params = dict(part.split("=") for part in row["params"].split())
        series = row["variant"] if row["variant"].startswith("gpu") else "cpu"
        curve = times.setdefault((int(params["d_model"]), params["kernel"], series), {})
        rows, us = int(params["rows"]), float(row["median_us"])
        curve[rows] = min(us, curve.get(rows, us))
    return times


def draw(times, model, title, footer, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lines = -(-len(OPERATIONS) // COLUMNS)
    panel, gap, top, bottom = 1.28, 0.42, 1.18, 0.98
    height = top + lines * panel + (lines - 1) * gap + bottom
    with plt.rc_context(plot.STYLE):
        fig = plt.figure(figsize=(plot.FIGURE_WIDTH, height), dpi=200)
        values = [us for key, curve in times.items() if key[0] == model for us in curve.values()]
        rows = sorted({n for key, curve in times.items() if key[0] == model for n in curve})
        for index, (operation, name) in enumerate(OPERATIONS):
            line, column = divmod(index, COLUMNS)
            above = top + line * (panel + gap)
            ax = fig.add_axes(
                (0.085 + 0.31 * column, 1 - (above + panel) / height, 0.27, panel / height)
            )
            for slot, (series, _) in enumerate(SERIES):
                curve = times[model, operation, series]
                ax.plot(
                    sorted(curve),
                    [curve[n] for n in sorted(curve)],
                    plot.SERIES_MARKERS[slot] + "-",
                    color=plot.SERIES_COLORS[slot],
                    markersize=3.6,
                    markeredgewidth=0.4,
                )
            ax.set_title(name, loc="left", fontsize=8, color=plot.INK)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_ylim(min(values) / 2, max(values) * 2)
            ax.set_xticks([n for n in rows if n in (1, 4, 16, 64, 256, 2048)])
            ax.xaxis.set_major_formatter(lambda n, _: f"{n:,.0f}".replace(",", " "))
            ax.set_yticks([1, 100, 10000, 1000000], ["1 µs", "100 µs", "10 ms", "1 s"])
            ax.set_ylim(min(values) / 2, max(values) * 2)
            ax.minorticks_off()
            if column > 0:
                ax.tick_params(labelleft=False)
            if line < lines - 1:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("filas")
        fig.text(
            0.04, 1 - 0.34 / height, title, fontsize=11.5, fontweight="bold", color=plot.INK
        )
        for slot, (_, name) in enumerate(SERIES):
            x = 0.04 + 0.24 * slot
            color = plot.SERIES_COLORS[slot]
            fig.text(x, 1 - 0.68 / height, "■", color=color, fontsize=10)
            fig.text(x + 0.025, 1 - 0.68 / height, name, color=plot.INK, fontsize=9)
        fig.text(
            0.04,
            0.16 / height,
            "Medianas de 20 corridas. La mejor CPU es la más rápida entre uno, 8 y 16 hilos. "
            f"Los pesos están siempre en la tarjeta.\n{footer}",
            fontsize=7.5,
            color=plot.INK_SECONDARY,
            linespacing=1.5,
        )
        fig.savefig(out)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("csv")
    options = parser.parse_args()
    row = plot.read_rows(options.csv)[0]
    footer = [row["device"], f"CUDA {row['cuda']}", f"driver {row['driver']}", row["cpu"]]
    times = read_times(options.csv)
    for model, name, file in MODELS:
        out = Path(options.csv).parent / file
        title = f"Desde cuántas filas conviene la GPU en cada operación, modelo {name}"
        draw(times, model, title, " · ".join(footer), out)
        print(out)


if __name__ == "__main__":
    main()
