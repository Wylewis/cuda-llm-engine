"""Dibuja el roofline de la tarjeta con los kernels del motor.

    python3 bench/plot_roofline.py results/rtx3060ti/roofline.csv

Deja dos figuras al lado del CSV, que escribe bench/roofline.py. roofline.png ubica cada
operacion en el prefill y en el decode, con los dos modelos. roofline_linear.png sigue a
la capa lineal grande segun las filas, en el motor y en PyTorch: sus tiempos salen de
gpu_linear_cool.csv y de torch_kernels.csv, en la misma carpeta. Necesita matplotlib.
"""

import argparse
import sys
from pathlib import Path

# Importar los scripts no debe dejar __pycache__ dentro del repo.
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import plot  # noqa: E402
import roofline  # noqa: E402

PHASES = (
    ("Decode, una secuencia", plot.SERIES_COLORS[0]),
    ("Decode, 16 secuencias", plot.SERIES_COLORS[1]),
    ("Prefill", plot.SERIES_COLORS[2]),
)
OPERATIONS = (
    ("linear", "Capas lineales", "o"),
    ("attention", "Atención", "s"),
    ("layer_norm", "LayerNorm", "^"),
    ("causal_conv", "Convolución", "D"),
)
X_LIMITS, Y_LIMITS = (0.2, 4096), (0.3, 60000)


def thousands(value):
    return f"{value:,.0f}".replace(",", " ")


def phase_of(params):
    """Su lugar en PHASES."""
    if params["phase"] == "prefill":
        return 2
    return 0 if params["rows"] == 1 else 1


def ceilings(rows):
    """GB/s de lectura y GFLOP/s de calculo, medidos."""
    found = {}
    for row in rows:
        params = roofline.parse(row["params"])
        for variant, amount in (("memory_read", "bytes"), ("multiply_add", "flops")):
            if row["variant"] == variant:
                found[variant] = params[amount] / float(row["median_us"]) / 1e3
    return found["memory_read"], found["multiply_add"]


def point(flops, moved, us):
    """(operaciones por byte, GFLOP/s)."""
    return flops / moved, flops / us / 1e3


def draw_roof(ax, memory, compute):
    knee = compute / memory
    ax.plot([X_LIMITS[0], knee], [X_LIMITS[0] * memory, compute], color=plot.INK_SECONDARY, lw=1.6)
    ax.plot([knee, X_LIMITS[1]], [compute, compute], color=plot.INK_SECONDARY, lw=1.6)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(*X_LIMITS)
    ax.set_ylim(*Y_LIMITS)
    ticks = [0.25, 1, 4, 16, 64, 256, 1024]
    ax.set_xticks(ticks, ["0,25", *(thousands(tick) for tick in ticks[1:])])
    ax.set_yticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1 000", "10 000"])
    ax.minorticks_off()
    ax.set_xlabel("operaciones por byte")


def finish(fig, height, title, note, environment, out):
    fig.text(
        0.04, 1 - 0.34 / height, title, fontsize=11.5, fontweight="bold", color=plot.INK
    )
    footer = [environment["device"], f"CUDA {environment['cuda']}"]
    footer += [f"driver {environment['driver']}", environment["cpu"]]
    fig.text(
        0.04,
        0.16 / height,
        f"{note}\n{' · '.join(footer)}",
        fontsize=7.5,
        color=plot.INK_SECONDARY,
        linespacing=1.5,
    )
    fig.savefig(out)


def draw_kernels(plt, rows, out):
    memory, compute = ceilings(rows)
    height = 5.05
    fig = plt.figure(figsize=(plot.FIGURE_WIDTH, height), dpi=200)
    for index, (width, name) in enumerate(((256, "Modelo entrenado"), (1024, "Modelo grande"))):
        ax = fig.add_axes((0.1 + 0.46 * index, 1.12 / height, 0.4, 2.55 / height))
        draw_roof(ax, memory, compute)
        ax.set_title(name, loc="left", fontsize=9.5, fontweight="bold", color=plot.INK)
        if index == 0:
            ax.set_ylabel("GFLOP/s")
        else:
            ax.tick_params(labelleft=False)
        for row in rows:
            params = roofline.parse(row["params"])
            if params.get("d_model") != width or "flops" not in params:
                continue
            _, color = PHASES[phase_of(params)]
            order = [key for key, _, _ in OPERATIONS].index(row["variant"])
            where = point(params["flops"], params["bytes"], float(row["median_us"]))
            # Las capas lineales van encima de todo: son casi todo el calculo, y en el
            # decode caen pegadas a la atencion.
            ax.plot(*where, OPERATIONS[order][2], color=color, markersize=6.5, zorder=9 - order)
    for index, (name, color) in enumerate(PHASES):
        x = 0.04 + 0.25 * index
        fig.text(x, 1 - 0.66 / height, "■", color=color, fontsize=10)
        fig.text(x + 0.025, 1 - 0.66 / height, name, color=plot.INK, fontsize=9)
    legend = [
        plt.Line2D([], [], marker=shape, linestyle="", color=plot.INK_SECONDARY, label=name)
        for _, name, shape in OPERATIONS
    ]
    fig.legend(
        handles=legend,
        loc="upper left",
        bbox_to_anchor=(0.025, 1 - 0.72 / height),
        ncols=4,
        handletextpad=0.1,
        columnspacing=1.6,
        fontsize=9,
    )
    finish(
        fig,
        height,
        "Qué frena a cada operación, y cuánto le falta para el techo",
        f"La línea es lo mejor que permite la tarjeta: lee {thousands(memory)} GB/s y hace "
        f"{thousands(compute)} GFLOP/s, medidos. Tiempo de los kernels\nsegún Nsight Systems, "
        "sin lo que cuesta lanzarlos. Bytes: cada dato leído una vez.",
        rows[0],
        out,
    )
    plt.close(fig)


def linear_times(folder):
    """Por filas, lo que tarda la capa de 1024 a 4096 en el motor y en PyTorch."""
    ours, torch = {}, {}
    # gpu_linear_cool.csv es gpu_linear_bench repetido con la tarjeta fria; quien lo
    # mide una sola vez tiene gpu_linear.csv.
    cool = folder / "gpu_linear_cool.csv"
    ours_file = cool if cool.exists() else folder / "gpu_linear.csv"
    for path, times in ((ours_file, ours), (folder / "torch_kernels.csv", torch)):
        for row in plot.read_rows(str(path)):
            params = dict(part.split("=") for part in row["params"].split() if "=" in part)
            known = row["variant"] in ("warp", "tiled", "registers", "torch_linear")
            if known and params.get("shape") == "big":
                rows = int(params["rows"])
                times[rows] = min(times.get(rows, float("inf")), float(row["median_us"]))
    return (("Este motor", ours), ("PyTorch", torch))


def draw_linear(plt, rows, folder, out):
    memory, compute = ceilings(rows)
    height = 4.5
    fig = plt.figure(figsize=(plot.FIGURE_WIDTH, height), dpi=200)
    ax = fig.add_axes((0.1, 1.0 / height, 0.86, 2.75 / height))
    draw_roof(ax, memory, compute)
    ax.set_ylabel("GFLOP/s")
    ax.set_ylim(80, 40000)
    ax.set_yticks([100, 1000, 10000], ["100", "1 000", "10 000"])
    for index, (name, times) in enumerate(linear_times(folder)):
        color = plot.SERIES_COLORS[index]
        spots = [point(*roofline.linear(n, 1024, 4096), us) for n, us in sorted(times.items())]
        ax.plot(*zip(*spots), plot.SERIES_MARKERS[index] + "-", color=color, zorder=3)
        for count, spot in zip(sorted(times), spots):
            # Con una fila los dos estan en el mismo punto: basta un rotulo.
            if count == 1 and index == 1:
                continue
            ax.annotate(
                "una fila" if count == 1 else thousands(count),
                spot,
                xytext=(6, -11),
                textcoords="offset points",
                fontsize=8,
                color=plot.INK,
            )
        fig.text(0.04 + 0.17 * index, 1 - 0.66 / height, "■", color=color, fontsize=10)
        fig.text(0.065 + 0.17 * index, 1 - 0.66 / height, name, color=plot.INK, fontsize=9)
    finish(
        fig,
        height,
        "La capa lineal de 1 024 a 4 096 según cuántas filas se calculan juntas",
        "Los números son las filas. Medianas de cada capa suelta; del motor, el kernel más rápido "
        "con esa cantidad. PyTorch llama a cuBLAS.",
        rows[0],
        out,
    )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("csv")
    options = parser.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = Path(options.csv).parent
    rows = plot.read_rows(options.csv)
    with plt.rc_context(plot.STYLE):
        draw_kernels(plt, rows, folder / "roofline.png")
        draw_linear(plt, rows, folder, folder / "roofline_linear.png")
    print(f"{folder}/roofline.png y roofline_linear.png")


if __name__ == "__main__":
    main()
