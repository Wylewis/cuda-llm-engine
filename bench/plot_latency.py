"""Como se reparte lo que espera cada peticion del servidor.

    python3 bench/plot_latency.py results/rtx3060ti/server_latency.csv

El CSV lo escribe server_bench con --latencies: una fila por peticion. Cada curva dice
que parte de las peticiones termino en ese tiempo o menos, segun cuantos clientes hay,
con un lugar del lote para cada uno. El entorno sale de server.csv, en la misma carpeta.
Necesita matplotlib.
"""

import argparse
import csv
import sys
from pathlib import Path

# Importar los scripts no debe dejar __pycache__ dentro del repo.
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import plot  # noqa: E402

PANELS = (
    ("first_token_ms", "Hasta el primer token"),
    ("total_ms", "Hasta la respuesta completa"),
)
MARKS = (0.5, 0.95)


def read_latencies(path):
    """{clientes: [peticiones]} de los casos con un lugar por cliente."""
    cases = {}
    with open(path, encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["variant"] == "gpu" and row["clients"] == row["slots"]:
                cases.setdefault(int(row["clients"]), []).append(row)
    return dict(sorted(cases.items()))


def at_most(values, share):
    """El tiempo en que ya termino esa parte, con la interpolacion del arnes."""
    position = share * (len(values) - 1)
    below = int(position)
    above = min(below + 1, len(values) - 1)
    return values[below] + (position - below) * (values[above] - values[below])


def draw(cases, footer, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    height = 4.5
    with plt.rc_context(plot.STYLE):
        fig = plt.figure(figsize=(plot.FIGURE_WIDTH, height), dpi=200)
        for index, (field, title) in enumerate(PANELS):
            ax = fig.add_axes((0.085 + 0.475 * index, 1.17 / height, 0.4, 2.25 / height))
            ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold", color=plot.INK)
            for slot, (clients, requests) in enumerate(cases.items()):
                values = sorted(float(request[field]) for request in requests)
                shares = [100 * (i + 1) / len(values) for i in range(len(values))]
                color = plot.SERIES_COLORS[slot]
                ax.step([values[0], *values], [0, *shares], where="post", color=color)
                for share in MARKS:
                    ax.plot(
                        at_most(values, share),
                        100 * share,
                        plot.SERIES_MARKERS[slot],
                        color=color,
                        zorder=3,
                    )
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(lambda value, _: f"{value:g}".replace(".", ","))
            ax.xaxis.set_minor_formatter(lambda *_: "")
            ax.set_ylim(0, 102)
            ax.set_yticks([0, 25, 50, 75, 95], ["0", "25 %", "50 %", "75 %", "95 %"])
            ax.set_xlabel("milisegundos")
            if index == 1:
                ax.tick_params(labelleft=False)
        fig.text(
            0.04,
            1 - 0.34 / height,
            "Qué parte de las peticiones ya recibió su respuesta",
            fontsize=11.5,
            fontweight="bold",
            color=plot.INK,
        )
        x = 0.04
        for slot, clients in enumerate(cases):
            name = "Un cliente" if clients == 1 else f"{clients} clientes"
            fig.text(x, 1 - 0.66 / height, "■", color=plot.SERIES_COLORS[slot], fontsize=10)
            fig.text(x + 0.025, 1 - 0.66 / height, name, color=plot.INK, fontsize=9)
            x += 0.165
        counts = [len(requests) for requests in cases.values()]
        most = f"{max(counts):,}".replace(",", " ")
        empty = sum(request["tokens"] == "0" for case in cases.values() for request in case)
        fig.text(
            0.04,
            0.16 / height,
            f"Los puntos marcan la mitad y el 95 %. Entre {min(counts)} y {most} peticiones por "
            f"curva, de 16 a 112 tokens. El {100 * empty / sum(counts):.0f} %\nno genera ninguno: "
            f"el modelo cierra el texto enseguida, y son el escalón de la derecha.\n{footer}",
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
    folder = Path(options.csv).parent
    row = plot.read_rows(str(folder / "server.csv"))[0]
    footer = [row["device"], f"CUDA {row['cuda']}", f"driver {row['driver']}", row["cpu"]]
    out = folder / "server_latency.png"
    draw(read_latencies(options.csv), " · ".join(footer), out)
    print(out)


if __name__ == "__main__":
    main()
