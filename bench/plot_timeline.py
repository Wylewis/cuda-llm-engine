"""Dibuja las lineas de tiempo que grabo Nsight Systems.

    python3 bench/plot_timeline.py results/rtx3060ti/timeline.csv --view run
    python3 bench/plot_timeline.py results/rtx3060ti/timeline.csv --view step

Al lado de timeline.csv tiene que estar timeline_events.csv; los dos los escribe
bench/nsys_summary.py. `run` muestra una corrida entera del servidor, con una peticion
y con 16. `step` muestra un paso de decode con cada kernel, en el motor y en PyTorch.
Necesita matplotlib.
"""

import argparse
import csv
import re
import sys
from pathlib import Path

# Importar los scripts no debe dejar __pycache__ dentro del repo.
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import plot  # noqa: E402

TRACK = "#eeeeee"
MODELS = {"256": "modelo entrenado", "1024": "modelo grande"}
VARIANTS = {"engine": "Este motor", "eager": "PyTorch", "compiled": "PyTorch, compilado"}
# Que hace cada kernel segun su nombre. Los del motor se llaman como la operacion;
# los de PyTorch, como en cuBLAS y en ATen. `kernel`, a secas, es gemvx::kernel, y
# globalKernel y splitKreduce terminan un producto: los tres son de cuBLAS.
KINDS = (
    ("Capas lineales", plot.SERIES_COLORS[0], re.compile(r"^linear|gemm|gemv|splitK|globalK|^kernel$")),
    ("Atención", plot.SERIES_COLORS[1], re.compile(r"^attention|^fmha")),
    ("Lo demás", "#8a8a8a", re.compile("")),
)


def thousands(value):
    return f"{value:,.0f}".replace(",", " ")


def kind_of(name):
    return next(index for index, (_, _, names) in enumerate(KINDS) if names.search(name))


def read_events(path):
    """Por modelo, variante, clientes y vista, sus eventos en milisegundos."""
    cases = {}
    with open(path, encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            key = (row["model"], row["variant"], int(row["clients"]), row["view"])
            times = (float(row["start_us"]) / 1e3, float(row["end_us"]) / 1e3)
            cases.setdefault(key, []).append((row["kind"], row["name"], *times))
    return cases


def environment(path):
    row = plot.read_rows(path)[0]
    return f"{row['device']} · CUDA {row['cuda']} · driver {row['driver']} · {row['cpu']}"


def bars(ax, lane, events, color, height=0.56):
    spans = [(start, end - start) for _, _, start, end in events]
    # Sin ajustar al pixel: una barra mas fina que uno lo tine en proporcion a lo que
    # dura. Ajustada, desapareceria o pareceria mas larga.
    ax.broken_barh(
        spans,
        (lane - height / 2, height),
        facecolors=color,
        linewidth=0,
        antialiaseds=True,
        snap=False,
        zorder=3,
    )


def style_lanes(ax, names):
    ax.set_yticks(range(len(names)), names, fontsize=8.5)
    ax.set_ylim(len(names) - 0.45, -0.6)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)


def draw_run(ax, cases, clients):
    """Los rangos de una corrida: cada uno en la fila de lo que hace."""
    events = cases["256", "engine", clients, "run"]
    total = next(end for _, name, _, end in events if name == "total")
    lanes = (("tokenize", 2), ("prefill", 1), ("decode", 0))
    labels = []
    for lane, (name, color) in enumerate(lanes):
        found = [event for event in events if event[1] == name]
        bars(ax, lane, found, plot.SERIES_COLORS[color])
        spent = sum(end - start for _, _, start, end in found)
        labels.append(f"{name} × {len(found)}")
        # El tokenizador corre en los hilos de los clientes, a la vez que lo demas.
        ax.annotate(
            f"{plot.format_number(spent, 2)} ms",
            (1.012, lane),
            xycoords=("axes fraction", "data"),
            va="center",
            fontsize=8.5,
            color=plot.INK,
        )
    style_lanes(ax, labels)
    requests = "Una petición" if clients == 1 else f"{clients} peticiones a la vez"
    tokens = 64 * clients
    milliseconds = plot.format_number(total, 3)
    rate = thousands(round(tokens / total * 1e3, -2))
    ax.set_xlim(0, total)
    return f"{requests}: {thousands(tokens)} tokens en {milliseconds} ms, {rate} por segundo"


def draw_step(ax, cases, model, clients):
    """Un paso de decode: los kernels de cada lado, y de fondo cuanto duro el paso."""
    for lane, variant in enumerate(VARIANTS):
        events = cases[model, variant, clients, "decode"]
        step = next(end for kind, name, _, end in events if (kind, name) == ("range", "decode"))
        bars(ax, lane, [("", "", 0.0, step)], TRACK, height=0.66)
        kernels = [event for event in events if event[0] == "kernel"]
        for index, (_, color, _) in enumerate(KINDS):
            bars(ax, lane, [event for event in kernels if kind_of(event[1]) == index], color)
        busy = sum(end - start for _, _, start, end in kernels)
        ax.annotate(
            f"{plot.format_number(step, 2)} ms, {len(kernels)} kernels, {100 * busy / step:.0f} %",
            (1.012, lane),
            xycoords=("axes fraction", "data"),
            va="center",
            fontsize=8.5,
            color=plot.INK,
        )
    style_lanes(ax, list(VARIANTS.values()))
    sequences = "una secuencia" if clients == 1 else f"{clients} secuencias"
    return f"{MODELS[model].capitalize()}, {sequences}"


VIEWS = {
    "run": {
        "title": "El servidor del submit al último token, con el modelo entrenado",
        "panels": [("run", 1), ("run", 16)],
        "note": "Nsight Systems. Cada barra es un rango del motor; a la derecha, lo que suman. "
        "Prompt de 64 tokens y 64 más.",
        "right": 0.9,
    },
    "step": {
        "title": "Un paso de decode: qué hace la tarjeta y cuánto espera",
        "panels": [("256", 1), ("1024", 1), ("1024", 16)],
        "note": "En gris claro, la tarjeta espera; a la derecha, qué parte del paso calcula. "
        "Nsight Systems alarga los pasos:\nlos de PyTorch, entre un 39 y un 48 %; "
        "compilado, un tercio; los del motor, menos de un 10 %.",
        "right": 0.725,
    },
}


def draw(cases, view, footer, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    spec = VIEWS[view]
    panel, gap, top, bottom = 1.02, 0.72, 1.0, 0.95
    if view == "step":
        top, bottom = top + 0.3, bottom + 0.15
    count = len(spec["panels"])
    height = top + panel * count + gap * (count - 1) + bottom
    with plt.rc_context(plot.STYLE):
        fig = plt.figure(figsize=(plot.FIGURE_WIDTH, height), dpi=200)
        left, right = 0.185, spec["right"]

        def at(inches):
            return 1 - inches / height

        axes = []
        for index, (what, clients) in enumerate(spec["panels"]):
            above = top + index * (panel + gap)
            ax = fig.add_axes((left, at(above + panel), right - left, panel / height))
            if view == "run":
                title = draw_run(ax, cases, clients)
            else:
                title = draw_step(ax, cases, what, clients)
            fig.text(0.04, at(above - 0.12), title, fontsize=9.5, fontweight="bold", color=plot.INK)
            axes.append(ax)
        # Las dos corridas se comparan entre si, asi que van en la misma escala. Los
        # pasos de modelos distintos, no.
        limit = max(ax.get_xlim()[1] for ax in axes)
        for ax in axes:
            ax.set_xlim(0, limit if view == "run" else ax.dataLim.x1)
            ax.xaxis.set_major_formatter(lambda value, _: f"{value:g}".replace(".", ","))
        axes[-1].set_xlabel("milisegundos")
        fig.text(0.04, at(0.34), spec["title"], fontsize=11.5, fontweight="bold", color=plot.INK)
        if view == "step":
            x = 0.04
            for name, color, _ in KINDS:
                fig.text(x, at(0.68), "■", color=color, fontsize=10)
                fig.text(x + 0.025, at(0.68), name, color=plot.INK, fontsize=9)
                x += 0.06 + 0.0105 * len(name)
        fig.text(
            0.04,
            0.16 / height,
            spec["note"] + "\n" + footer,
            fontsize=7.5,
            color=plot.INK_SECONDARY,
            linespacing=1.5,
        )
        fig.savefig(out)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("csv")
    parser.add_argument("--view", required=True, choices=VIEWS)
    options = parser.parse_args()
    folder = Path(options.csv).parent
    out = folder / f"timeline_{options.view}.png"
    cases = read_events(folder / "timeline_events.csv")
    draw(cases, options.view, environment(options.csv), out)
    print(out)


if __name__ == "__main__":
    main()
