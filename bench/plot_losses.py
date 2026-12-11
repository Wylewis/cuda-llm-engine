#!/usr/bin/env python3
"""Grafica la curva de perdida de un entrenamiento.

  python3 bench/plot_losses.py results/rtx3060ti/training/base_s1337.csv \\
      --summary results/rtx3060ti/training/summary.csv

El CSV es el losses.csv que escribe third_party/reference/train.py. En cada
evaluacion anota la perdida de entrenamiento, que es la media de los pasos
desde la evaluacion anterior, y la de validacion, medida sobre una muestra fija
de ese archivo. Arriba van las dos curvas; abajo, su diferencia, que es lo que
dice si el modelo esta memorizando el archivo de entrenamiento.

`--reference "texto=valor"` marca un nivel con una linea horizontal: por
ejemplo, donde termino otro entrenamiento. `--ymax` corta el eje de la perdida:
las primeras evaluaciones son tan altas que, a escala completa, aplastan la
parte donde las dos curvas se separan. Con --summary, el pie lleva las opciones
y el entorno del entrenamiento, tomados del resumen que escribe
bench/training_summary.py.

Usa el estilo de bench/plot.py. Necesita matplotlib.
"""

import argparse
import csv
import os
import sys
import textwrap

import plot
from plot import PlotError

LOSS_COLUMNS = ("step", "train_loss", "val_loss")
SERIES = (("entrenamiento", "train_loss"), ("validación", "val_loss"))
PLOT_HEIGHT = 4.1
THIN_SPACE = "\u202f"


def read_losses(path):
    """Las evaluaciones de `path`: paso, perdida de entrenamiento y de validacion."""
    try:
        with open(path, newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
    except OSError as error:
        raise PlotError(f"no se pudo leer {path}: {error}")
    if not rows:
        raise PlotError(f"{path} no tiene evaluaciones")
    missing = [column for column in LOSS_COLUMNS if column not in rows[0]]
    if missing:
        raise PlotError(f"a {path} le faltan columnas: {', '.join(missing)}")
    try:
        losses = [
            {
                "step": int(row["step"]),
                "train_loss": float(row["train_loss"]),
                "val_loss": float(row["val_loss"]),
            }
            for row in rows
        ]
    except (TypeError, ValueError):
        raise PlotError(f"{path} tiene una fila que no son numeros")
    steps = [row["step"] for row in losses]
    if steps != sorted(set(steps)):
        raise PlotError(f"{path}: los pasos no van en orden creciente")
    return losses


def read_summary_row(path, variant):
    """La fila de `variant` en el resumen de bench/training_summary.py."""
    try:
        with open(path, newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
    except OSError as error:
        raise PlotError(f"no se pudo leer {path}: {error}")
    for row in rows:
        if row.get("variant") == variant:
            return row
    raise PlotError(f"{path} no tiene una fila para {variant}")


def parse_reference(text):
    """`texto=valor` de la opcion --reference."""
    label, separator, value = text.rpartition("=")
    try:
        if not separator or not label.strip():
            raise ValueError(text)
        return plot.Reference(label.strip(), float(value))
    except ValueError:
        raise PlotError(f"--reference espera texto=valor y recibio '{text}'")


def format_count(value):
    """Entero con los miles separados por un espacio fino desde las cinco cifras."""
    digits = str(int(value))
    if len(digits) < 5:
        return digits
    groups = []
    while digits:
        groups.append(digits[-3:])
        digits = digits[:-3]
    return THIN_SPACE.join(reversed(groups))


def format_signed(value):
    text = plot.format_number(value, 2)
    return text if value <= 0 or text == "0" else "+" + text


def summary_lines(row):
    """Las opciones y el entorno de un entrenamiento, para el pie de la figura."""
    millions = plot.format_number(int(row["parameters"]) / 1e6)
    options = [
        f"{row['variant']}: {format_count(row['steps'])} pasos",
        f"semilla {row['seed']}",
        row["precision"],
        f"{millions} M de parámetros",
        plot.format_time(float(row["train_seconds"]) * 1e6),
    ]
    hardware = []
    if row["device"] not in ("", "-"):
        hardware.append(row["device"])
    if row["cuda"] not in ("", "-"):
        hardware.append("CUDA " + row["cuda"])
    if row["driver"] not in ("", "-"):
        hardware.append("driver " + row["driver"])
    hardware += ["PyTorch " + row["torch"], row["cpu"]]
    return [" · ".join(options), " · ".join(hardware)]


def visible_rows(losses, y_max):
    """Las evaluaciones que entran en un eje de perdida cortado en `y_max`."""
    if y_max is None:
        return losses
    rows = [row for row in losses if max(row["train_loss"], row["val_loss"]) <= y_max]
    if not rows:
        raise PlotError(f"--ymax {y_max} deja fuera todas las evaluaciones")
    return rows


def crop_note(losses, y_max):
    """La linea del pie que avisa del corte del eje, o None si no deja nada fuera."""
    hidden = len(losses) - len(visible_rows(losses, y_max))
    if hidden == 0:
        return None
    what = "1 evaluación" if hidden == 1 else f"{hidden} evaluaciones"
    return f"El eje de la pérdida se corta en {plot.format_number(y_max)} y deja fuera {what}."


def build_series(losses):
    """Una serie por curva, con la forma que usan los rotulos de bench/plot.py."""
    series = []
    for slot, (name, column) in enumerate(SERIES):
        points = [plot.Point(row["step"], row[column], row[column], row[column]) for row in losses]
        series.append(plot.Series(name, slot, points))
    return series


def draw(losses, out_path, title, references=(), summary=None, y_max=None):
    try:
        import matplotlib
    except ImportError:
        raise PlotError("falta matplotlib: pip install matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import ticker

    shown = visible_rows(losses, y_max)
    series = build_series(losses)
    table = plot.Table("losses", "step", series, list(references), {}, [])
    end_labels = {
        entry.name: f"{entry.name}  {plot.format_number(entry.points[-1].median)}"
        for entry in series
    }
    title_lines = textwrap.wrap(title, plot.TITLE_WIDTH)
    footer_lines = [
        "Pérdida: entropía cruzada media, en nats por token. Entrenamiento: media de los pasos "
        "desde la evaluación anterior.",
        "Validación: una muestra fija de ese archivo, la misma en cada evaluación.",
    ]
    if crop_note(losses, y_max):
        footer_lines.append(crop_note(losses, y_max))
    if summary:
        footer_lines += summary_lines(summary)

    edge = plot.FIGURE_EDGE
    width = plot.FIGURE_WIDTH
    left = 0.85
    right = edge + 0.17 + 0.062 * max(len(label) for label in end_labels.values())
    title_height = 0.2 * len(title_lines)
    top = edge + title_height + 0.26 + 0.14
    bottom = 0.68 + 0.145 * len(footer_lines)
    height = top + PLOT_HEIGHT + bottom

    with plt.rc_context(plot.STYLE):
        fig = plt.figure(figsize=(width, height))
        grid = fig.add_gridspec(
            nrows=2,
            ncols=1,
            height_ratios=(3.4, 1),
            hspace=0.22,
            left=left / width,
            right=1 - right / width,
            top=1 - top / height,
            bottom=bottom / height,
        )
        ax = fig.add_subplot(grid[0])
        # Con muchas evaluaciones los marcadores se tocan: se dibuja uno cada
        # tantas, contando desde la ultima para que el final de la linea lo tenga.
        every = max(1, round(len(losses) / 12))
        marked = ((len(losses) - 1) % every, every)
        for entry in series:
            ax.plot(
                [point.x for point in entry.points],
                [point.median for point in entry.points],
                color=plot.SERIES_COLORS[entry.slot],
                marker=plot.SERIES_MARKERS[entry.slot],
                markevery=marked,
                label=entry.name,
            )
        ax.set_xlim(left=0)
        ax.margins(x=0.03)
        if y_max is not None:
            lowest = min(min(row["train_loss"], row["val_loss"]) for row in shown)
            ax.set_ylim(lowest - 0.05 * (y_max - lowest), y_max)
        ax.set_ylabel("pérdida, nats por token")
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: plot.format_number(v)))
        for reference in references:
            text = f"{reference.name}  {plot.format_number(reference.median)}"
            plot.label_reference(ax, reference.median, text, "right")
        ax.tick_params(labelbottom=False)

        gap_ax = fig.add_subplot(grid[1], sharex=ax)
        gaps = [row["val_loss"] - row["train_loss"] for row in shown]
        gap_ax.axhline(0, color=plot.AXIS, linewidth=0.75, zorder=1.5)
        gap_ax.plot(
            [row["step"] for row in losses],
            [row["val_loss"] - row["train_loss"] for row in losses],
            color=plot.INK_SECONDARY,
            marker="o",
            markersize=4,
            markeredgewidth=0.75,
            markevery=marked,
            linewidth=1.25,
        )
        reach = max(max(gaps), -min(gaps), 0.01)
        gap_ax.set_ylim(min(min(gaps), 0) - 0.15 * reach, max(max(gaps), 0) + 0.25 * reach)
        gap_ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=3))
        gap_ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: format_signed(v)))
        gap_ax.set_title(
            "Diferencia: validación menos entrenamiento",
            loc="left",
            fontsize=8,
            color=plot.INK_SECONDARY,
            pad=5,
        )
        gap_ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: format_count(v)))
        gap_ax.set_xlabel("paso de entrenamiento")
        plot.label_line_ends(fig, ax, table, end_labels)

        fig.text(
            edge / width,
            1 - edge / height,
            "\n".join(title_lines),
            ha="left",
            va="top",
            fontsize=11,
            fontweight="bold",
            linespacing=1.3,
        )
        fig.legend(
            *ax.get_legend_handles_labels(),
            loc="upper left",
            bbox_to_anchor=(edge / width, 1 - (edge + title_height + 0.06) / height),
            ncol=4,
            borderpad=0,
            borderaxespad=0,
            handlelength=2.2,
            columnspacing=1.6,
            labelcolor=plot.INK,
        )
        fig.text(
            edge / width,
            0.14 / height,
            "\n".join(footer_lines),
            ha="left",
            va="bottom",
            fontsize=7,
            color=plot.INK_SECONDARY,
            linespacing=1.5,
        )

        directory = os.path.dirname(out_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        extension = os.path.splitext(out_path)[1].lower()
        metadata = {".png": {"Software": None}, ".svg": {"Date": None}}.get(extension)
        fig.savefig(out_path, dpi=200, metadata=metadata)
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Grafica la curva de perdida de un entrenamiento.",
        epilog="Sin --out la figura queda junto al CSV, con su mismo nombre.",
    )
    parser.add_argument("csv", help="losses.csv escrito por train.py")
    parser.add_argument("--summary", metavar="CSV", help="resumen de training_summary.py")
    parser.add_argument(
        "--variant", help="fila del resumen; por defecto, el nombre del CSV sin extension"
    )
    parser.add_argument(
        "--reference",
        action="append",
        default=[],
        metavar="TEXTO=VALOR",
        help="nivel a marcar con una linea horizontal; se puede repetir",
    )
    parser.add_argument(
        "--ymax", type=float, metavar="VALOR", help="corta el eje de la perdida en este valor"
    )
    parser.add_argument("--title", help="titulo de la figura")
    parser.add_argument("--out", metavar="ARCHIVO", help="figura a escribir (.png, .svg, .pdf)")
    args = parser.parse_args(argv)

    variant = args.variant or os.path.splitext(os.path.basename(args.csv))[0]
    out_path = args.out or os.path.splitext(args.csv)[0] + ".png"
    try:
        losses = read_losses(args.csv)
        references = [parse_reference(text) for text in args.reference]
        summary = read_summary_row(args.summary, variant) if args.summary else None
        title = args.title or f"Pérdida de entrenamiento y de validación de {variant}"
        draw(losses, out_path, title, references, summary, args.ymax)
    except PlotError as error:
        print(f"plot_losses.py: {error}", file=sys.stderr)
        return 1
    print(f"{out_path}: {len(losses)} evaluaciones")
    return 0


if __name__ == "__main__":
    sys.exit(main())
