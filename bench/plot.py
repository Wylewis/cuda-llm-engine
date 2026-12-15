#!/usr/bin/env python3
"""Grafica un CSV del arnes de benchmarks (bench/harness.h).

  python3 bench/plot.py results/rtx3060ti/launch_overhead.csv
  python3 bench/plot.py results/rtx3060ti/launch_overhead.csv --view speedup --baseline cpu_seq
  python3 bench/plot.py results/rtx3060ti/pool.csv --x threads --view scaling

La vista `time` dibuja la mediana de cada serie contra el parametro que cambia,
con el rango entre cuartiles como banda y, debajo, ese rango como porcentaje de
la mediana. La vista `speedup` divide la mediana de una serie de referencia
entre la de las demas. La vista `scaling` divide el primer punto de cada serie
entre los demas de esa misma serie, y dibuja al lado la recta de lo ideal:
sirve para ver cuanto se gana al dar mas hilos. Una variante sin el parametro
del eje (un costo fijo, por ejemplo) sale como linea horizontal.

`params` en el CSV es una lista de `clave=valor` separados por espacios. Una
serie es una variante mas los parametros que no van en el eje. Con --series se
eligen tambien las lineas horizontales: solo salen las que se nombran.

El pie de cada figura lleva el entorno de la medicion, tomado del CSV.
Necesita matplotlib; lo demas es la biblioteca estandar.
"""

import argparse
import csv
import math
import os
import sys
import textwrap
from dataclasses import dataclass, replace

# Paleta categorica en orden fijo. El orden es lo que mantiene distinguibles a
# las series vecinas con daltonismo: no se reordena ni se le agregan colores.
SERIES_COLORS = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
)
# Cuatro de esos colores contrastan poco con el fondo blanco: la forma del
# marcador y el rotulo al final de la linea identifican la serie sin el color.
SERIES_MARKERS = ("o", "s", "^", "D", "v", "p", "<", ">")
MAX_DIRECT_LABELS = 4
MAX_LEGEND_COLUMNS = 4

# Medidas de la figura, en pulgadas. El texto se ubica en pulgadas para que no
# se mueva al cambiar el alto de la figura.
FIGURE_WIDTH = 7.6
FIGURE_EDGE = 0.3
PLOT_HEIGHT = {"time": 4.1, "speedup": 2.9, "scaling": 3.6}
TITLE_WIDTH = 78  # caracteres que entran en el ancho de la figura

SURFACE = "#ffffff"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "text.color": INK,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.75,
    "axes.labelcolor": INK_SECONDARY,
    "axes.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.75,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": INK_SECONDARY,
    "ytick.labelcolor": INK_SECONDARY,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "ytick.minor.size": 2,
    "lines.linewidth": 1.5,
    "lines.markersize": 6.5,
    "lines.markeredgewidth": 1.0,
    "lines.markeredgecolor": SURFACE,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "legend.frameon": False,
    "legend.fontsize": 8.5,
}

QUARTILE_COLUMNS = ("q1_us", "median_us", "q3_us")
MEASURE_COLUMNS = ("benchmark", "variant", "params", "runs") + QUARTILE_COLUMNS
ENVIRONMENT_COLUMNS = (
    "backend",
    "device",
    "cuda",
    "driver",
    "cpu",
    "threads",
    "compiler",
    "build",
)


class PlotError(Exception):
    """Un problema con los datos o las opciones, que se explica sin traza."""


@dataclass
class Point:
    x: float
    low: float  # primer cuartil
    median: float
    high: float  # tercer cuartil


@dataclass
class Series:
    name: str
    slot: int  # orden de aparicion en el CSV: de ahi sale su color
    points: list


@dataclass
class Reference:
    name: str
    median: float


@dataclass
class Table:
    benchmark: str
    x_key: str
    series: list
    references: list
    environment: dict
    runs: list


def unique(values):
    return list(dict.fromkeys(values))


def parse_params(text):
    """'n=1024 threads=8' -> {'n': '1024', 'threads': '8'}; '-' -> {}."""
    params = {}
    if text.strip() in ("", "-"):
        return params
    for item in text.split():
        key, separator, value = item.partition("=")
        if not separator or not key or not value:
            raise PlotError(f"params '{text}': se esperaba clave=valor y llego '{item}'")
        params[key] = value
    return params


def read_rows(path):
    try:
        with open(path, newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            header = reader.fieldnames or []
            rows = list(reader)
    except OSError as error:
        raise PlotError(f"{path}: {error.strerror}")
    missing = [name for name in MEASURE_COLUMNS + ENVIRONMENT_COLUMNS if name not in header]
    if missing:
        raise PlotError(f"{path}: faltan las columnas {', '.join(missing)}")
    if not rows:
        raise PlotError(f"{path}: no tiene mediciones")
    return rows


def build_table(rows, x_key=None):
    benchmarks = unique(row["benchmark"] for row in rows)
    if len(benchmarks) != 1:
        raise PlotError("el CSV mezcla benchmarks: " + ", ".join(benchmarks))
    environments = unique(tuple(row[name] for name in ENVIRONMENT_COLUMNS) for row in rows)
    if len(environments) != 1:
        raise PlotError("el CSV mezcla mediciones de entornos distintos")

    parsed = [(row, parse_params(row["params"])) for row in rows]
    keys = unique(key for _, params in parsed for key in params)
    if x_key is None:
        if not keys:
            raise PlotError("ninguna fila tiene parametros: no hay eje que graficar")
        if len(keys) > 1:
            raise PlotError("hay varios parametros; elija el del eje con --x: " + ", ".join(keys))
        x_key = keys[0]
    elif x_key not in keys:
        raise PlotError(f"ninguna fila tiene el parametro {x_key}; hay: " + ", ".join(keys))

    series = {}
    references = []
    for row, params in parsed:
        rest = " ".join(f"{key}={value}" for key, value in params.items() if key != x_key)
        name = f"{row['variant']} {rest}".strip()
        try:
            low, median, high = (float(row[column]) for column in QUARTILE_COLUMNS)
        except ValueError:
            raise PlotError(f"{name}: tiempos que no son numeros")
        if not 0 < low <= median <= high:
            raise PlotError(f"{name}: se esperaba 0 < q1 <= mediana <= q3")
        if x_key not in params:
            references.append(Reference(name, median))
            continue
        try:
            x = float(params[x_key])
        except ValueError:
            raise PlotError(f"{name}: {x_key}={params[x_key]} no es un numero")
        entry = series.setdefault(name, Series(name, len(series), []))
        entry.points.append(Point(x, low, median, high))

    for entry in series.values():
        entry.points.sort(key=lambda point: point.x)
        xs = [point.x for point in entry.points]
        if len(set(xs)) != len(xs):
            raise PlotError(f"{entry.name}: hay valores de {x_key} repetidos")

    try:
        runs = sorted(set(int(row["runs"]) for row in rows))
    except ValueError:
        raise PlotError("la columna runs tiene valores que no son enteros")
    environment = dict(zip(ENVIRONMENT_COLUMNS, environments[0]))
    return Table(benchmarks[0], x_key, list(series.values()), references, environment, runs)


def find_series(table, name):
    for entry in table.series:
        if entry.name == name:
            return entry
    available = ", ".join(entry.name for entry in table.series)
    raise PlotError(f"no existe la serie '{name}'; hay: {available}")


def select_series(table, names):
    """Deja las series y las referencias nombradas, en el orden del CSV."""
    known = [entry.name for entry in table.series] + [ref.name for ref in table.references]
    for name in names:
        if name not in known:
            raise PlotError(f"no existe la serie '{name}'; hay: " + ", ".join(known))
    return replace(
        table,
        series=[entry for entry in table.series if entry.name in names],
        references=[reference for reference in table.references if reference.name in names],
    )


def speedup_table(table, baseline_name):
    """Cuantas veces mas rapida que la referencia es cada una de las otras series."""
    baseline = find_series(table, baseline_name)
    base = {point.x: point for point in baseline.points}
    series = []
    for entry in table.series:
        if entry is baseline:
            continue
        # La banda combina cuartiles opuestos: el peor y el mejor cociente que
        # dan los rangos entre cuartiles de las dos series.
        points = [
            Point(
                point.x,
                base[point.x].low / point.high,
                base[point.x].median / point.median,
                base[point.x].high / point.low,
            )
            for point in entry.points
            if point.x in base
        ]
        if points:
            series.append(Series(entry.name, entry.slot, points))
    if not series:
        raise PlotError(f"no hay otra serie que comparar con '{baseline_name}'")
    return replace(table, series=series, references=[])


def scaling_table(table):
    """Cuantas veces mas rapida es cada serie que ella misma en su primer punto."""
    starts = unique(entry.points[0].x for entry in table.series)
    if len(starts) != 1:
        raise PlotError(
            f"las series no empiezan en el mismo {table.x_key}: "
            + ", ".join(format_number(start) for start in starts)
        )
    series = []
    for entry in table.series:
        base = entry.points[0]
        # La banda combina cuartiles opuestos, como en speedup_table.
        points = [
            Point(point.x, base.low / point.high, base.median / point.median, base.high / point.low)
            for point in entry.points
        ]
        series.append(Series(entry.name, entry.slot, points))
    return replace(table, series=series, references=[])


def palette_slots(series):
    """Color de cada serie. Sigue a la serie y no a su posicion en la figura:
    quitar una serie con --series no repinta a las que quedan."""
    limit = len(SERIES_COLORS)
    if len(series) > limit:
        raise PlotError(
            f"{len(series)} series y la paleta distingue {limit}: elija cuales con --series"
        )
    if all(entry.slot < limit for entry in series):
        return {entry.name: entry.slot for entry in series}
    return {entry.name: index for index, entry in enumerate(series)}


def round_significant(value, digits):
    if value == 0:
        return 0.0
    return round(value, digits - 1 - math.floor(math.log10(abs(value))))


def format_number(value, digits=3):
    """Numero con `digits` cifras significativas y coma decimal."""
    value = round_significant(value, digits)
    if value == 0:
        return "0"
    decimals = max(0, digits - 1 - math.floor(math.log10(abs(value))))
    text = f"{value:.{decimals}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text.replace(".", ",")


def format_time(microseconds, digits=3):
    value = round_significant(microseconds, digits)
    if value == 0:
        return "0"
    for scale, unit in ((1e6, "s"), (1e3, "ms"), (1.0, "µs"), (1e-3, "ns")):
        if abs(value) >= scale or unit == "ns":
            return f"{format_number(value / scale, digits)} {unit}"


def format_ratio(value):
    return format_number(value) + "×"


def log_base(values, min_ratio):
    """Base del eje logaritmico que conviene a `values`, o None si va lineal."""
    if min(values) <= 0 or max(values) / min(values) < min_ratio:
        return None
    powers_of_two = all(
        value >= 1 and value == int(value) and int(value) & (int(value) - 1) == 0
        for value in values
    )
    return 2 if powers_of_two else 10


def environment_lines(environment):
    """El entorno de la medicion: una linea para el hardware y otra para el software."""
    hardware = []
    if environment["device"] not in ("", "-"):
        hardware.append(environment["device"])
    if environment["cuda"] not in ("", "-"):
        hardware.append("CUDA " + environment["cuda"])
    if environment["driver"] not in ("", "-"):
        hardware.append("driver " + environment["driver"])
    hardware.append(f"{environment['cpu']} ({environment['threads']} hilos)")
    software = [environment["compiler"], environment["build"]]
    return [" · ".join(hardware), " · ".join(software)]


def legend_columns(names):
    """En cuantas columnas entra la leyenda sin salirse de la figura."""
    # Lo que ocupa una entrada, en pulgadas: el trazo, el nombre mas largo y la
    # separacion con la entrada siguiente.
    entry = 0.55 + 0.068 * max(len(name) for name in names)
    usable = FIGURE_WIDTH - 2 * FIGURE_EDGE
    return max(1, min(MAX_LEGEND_COLUMNS, int(usable / entry)))


def power_of_two_ticks(values, limit=8):
    """Marcas en potencias de dos que empiezan en el primer dato."""
    low = round(math.log2(min(values)))
    high = round(math.log2(max(values)))
    step = math.ceil((high - low + 1) / limit)
    return [2.0**exponent for exponent in range(low, high + 1, step)]


def runs_text(runs):
    if len(runs) == 1:
        return f"{runs[0]} corridas"
    return f"entre {runs[0]} y {runs[-1]} corridas"


def default_output(csv_path, view):
    stem = os.path.splitext(csv_path)[0]
    return stem + (".png" if view == "time" else f"_{view}.png")


def draw_series(ax, table, slots):
    """La mediana de cada serie, con su rango entre cuartiles como banda."""
    for entry in table.series:
        color = SERIES_COLORS[slots[entry.name]]
        xs = [point.x for point in entry.points]
        lows = [point.low for point in entry.points]
        highs = [point.high for point in entry.points]
        ax.fill_between(xs, lows, highs, color=color, alpha=0.18, linewidth=0)
        ax.plot(
            xs,
            [point.median for point in entry.points],
            color=color,
            marker=SERIES_MARKERS[slots[entry.name]],
            label=entry.name,
        )


def draw_spread(ax, table, slots):
    """El rango entre cuartiles de cada serie, como porcentaje de su mediana."""
    highest = 0.0
    for entry in table.series:
        percents = [100 * (point.high - point.low) / point.median for point in entry.points]
        highest = max(highest, max(percents))
        ax.plot(
            [point.x for point in entry.points],
            percents,
            color=SERIES_COLORS[slots[entry.name]],
            marker=SERIES_MARKERS[slots[entry.name]],
            markersize=5,
            markeredgewidth=0.75,
            linewidth=1.25,
        )
    # Aire arriba para que el punto mas alto no toque el rotulo del panel.
    ax.set_ylim(0, 1.15 * highest if highest > 0 else 1.0)


def spread_labels(positions, gap):
    """Separa posiciones ordenadas hasta que disten `gap`. Cada grupo que se
    aparta queda centrado sobre donde estaba, para moverse lo menos posible."""
    placed = []
    groups = []
    for index, position in enumerate(positions):
        if placed and position < placed[-1] + gap:
            placed.append(placed[-1] + gap)
            groups[-1].append(index)
        else:
            placed.append(position)
            groups.append([index])
    for group in groups:
        shift = sum(placed[index] - positions[index] for index in group) / len(group)
        for index in group:
            placed[index] -= shift
    # Al centrarse, un grupo pudo acercarse al de abajo.
    for index in range(1, len(placed)):
        placed[index] = max(placed[index], placed[index - 1] + gap)
    return placed


def label_line_ends(fig, ax, table, labels):
    """Nombre y ultimo valor al final de cada linea. Los rotulos que chocarian
    se separan y quedan unidos a su linea por un trazo fino."""
    fig.canvas.draw()
    points_per_pixel = 72.0 / fig.dpi
    ends = []
    for entry in table.series:
        last = entry.points[-1]
        y = ax.transData.transform((last.x, last.median))[1] * points_per_pixel
        ends.append((y, entry.name, last))
    ends.sort(key=lambda end: end[0])
    targets = spread_labels([y for y, _, _ in ends], 11.0)
    for (y, name, last), target in zip(ends, targets):
        leader = None
        if abs(target - y) > 0.5:
            leader = {
                "arrowstyle": "-",
                "color": AXIS,
                "linewidth": 0.75,
                "relpos": (0, 0.5),
                "shrinkA": 2,
                "shrinkB": 5,
            }
        ax.annotate(
            labels[name],
            xy=(last.x, last.median),
            xytext=(12, target - y),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=8,
            color=INK,
            annotation_clip=False,
            arrowprops=leader,
        )


def label_reference(ax, value, text, side):
    x, offset = (1.0, -4) if side == "right" else (0.0, 4)
    ax.axhline(value, color=INK_SECONDARY, linewidth=0.75, zorder=1.5)
    ax.annotate(
        text,
        xy=(x, value),
        xycoords=("axes fraction", "data"),
        xytext=(offset, 3),
        textcoords="offset points",
        ha=side,
        va="bottom",
        fontsize=7.5,
        color=INK_SECONDARY,
    )


def draw(table, view, out_path, title=None, x_label=None, baseline=None):
    try:
        import matplotlib
    except ImportError:
        raise PlotError("falta matplotlib: pip install matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import ticker

    slots = palette_slots(table.series)
    if view == "time":
        format_value = format_time
        method = f"Mediana de {runs_text(table.runs)}; banda: rango entre cuartiles."
    else:
        format_value = format_ratio
        method = (
            f"Cociente de medianas de {runs_text(table.runs)}; "
            "banda: cocientes entre cuartiles opuestos."
        )
    end_labels = {}
    if len(table.series) <= MAX_DIRECT_LABELS:
        end_labels = {
            entry.name: f"{entry.name}  {format_value(entry.points[-1].median)}"
            for entry in table.series
        }
    title_lines = textwrap.wrap(title or table.benchmark, TITLE_WIDTH)
    footer_lines = [method] + environment_lines(table.environment)
    columns = legend_columns([entry.name for entry in table.series])
    legend_rows = math.ceil(len(table.series) / columns) if len(table.series) > 1 else 0

    left = 0.85
    right = FIGURE_EDGE
    if end_labels:
        right += 0.17 + 0.062 * max(len(label) for label in end_labels.values())
    title_height = 0.2 * len(title_lines)
    top = FIGURE_EDGE + title_height + 0.26 * legend_rows + 0.14
    bottom = 0.68 + 0.145 * len(footer_lines)
    height = top + PLOT_HEIGHT[view] + bottom

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(FIGURE_WIDTH, height))
        grid = fig.add_gridspec(
            nrows=2 if view == "time" else 1,
            ncols=1,
            height_ratios=(3.4, 1) if view == "time" else (1,),
            hspace=0.22,
            left=left / FIGURE_WIDTH,
            right=1 - right / FIGURE_WIDTH,
            top=1 - top / height,
            bottom=bottom / height,
        )
        ax = fig.add_subplot(grid[0])
        draw_series(ax, table, slots)

        xs = [point.x for entry in table.series for point in entry.points]
        # Al escalar, lo ideal es una recta solo si los dos ejes son logaritmicos.
        x_base = log_base(xs, 1 if view == "scaling" else 64)
        if x_base:
            ax.set_xscale("log", base=x_base)
            ax.xaxis.set_minor_locator(ticker.NullLocator())
        if x_base == 2:
            ax.xaxis.set_major_locator(ticker.FixedLocator(power_of_two_ticks(xs)))
        if view == "scaling":
            ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: format_number(v)))
        ax.margins(x=0.03)

        if view == "time":
            values = [point.low for entry in table.series for point in entry.points]
            values += [point.high for entry in table.series for point in entry.points]
            values += [reference.median for reference in table.references]
            if log_base(values, 100):
                ax.set_yscale("log")
                ax.yaxis.set_minor_formatter(ticker.NullFormatter())
            else:
                ax.set_ylim(bottom=0)
            ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: format_time(v)))
            ax.set_ylabel("tiempo por operación")
            for reference in table.references:
                text = f"{reference.name}  {format_time(reference.median)}"
                label_reference(ax, reference.median, text, "right")

            spread = fig.add_subplot(grid[1], sharex=ax)
            draw_spread(spread, table, slots)
            spread.yaxis.set_major_locator(ticker.MaxNLocator(nbins=3))
            spread.yaxis.set_major_formatter(
                ticker.FuncFormatter(lambda v, _: format_number(v) + " %")
            )
            spread.set_title(
                "Dispersión: rango entre cuartiles como porcentaje de la mediana",
                loc="left",
                fontsize=8,
                color=INK_SECONDARY,
                pad=5,
            )
            ax.tick_params(labelbottom=False)
            bottom_axis = spread
        elif view == "scaling":
            first, last = min(xs), max(xs)
            ax.plot(
                [first, last],
                [1.0, last / first],
                color=INK_SECONDARY,
                linewidth=0.75,
                linestyle=(0, (4, 3)),
                marker="",
                zorder=1.5,
            )
            ax.annotate(
                "ideal",
                xy=(last, last / first),
                xytext=(-5, 3),
                textcoords="offset points",
                ha="right",
                va="bottom",
                fontsize=7.5,
                color=INK_SECONDARY,
            )
            ratios = [point.low for entry in table.series for point in entry.points]
            ratios += [point.high for entry in table.series for point in entry.points]
            ratios += [1.0, last / first]
            low = math.floor(math.log2(min(ratios)))
            high = math.ceil(math.log2(max(ratios)))
            ax.set_yscale("log", base=2)
            ax.set_ylim(2.0**low / 1.08, 2.0**high * 1.08)
            ax.yaxis.set_major_locator(
                ticker.FixedLocator([2.0**exponent for exponent in range(low, high + 1)])
            )
            ax.yaxis.set_minor_locator(ticker.NullLocator())
            ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: format_ratio(v)))
            ax.set_ylabel(f"veces más rápida que con {baseline}")
            # Sin rotulo: todas las lineas salen de 1× y el texto las taparia.
            ax.axhline(1.0, color=INK_SECONDARY, linewidth=0.75, zorder=1.5)
            bottom_axis = ax
        else:
            ax.set_yscale("log")
            ax.yaxis.set_minor_formatter(ticker.NullFormatter())
            ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: format_ratio(v)))
            ax.set_ylabel(f"veces más rápida que {baseline}")
            label_reference(ax, 1.0, f"igual que {baseline}", "left")
            bottom_axis = ax

        bottom_axis.set_xlabel(x_label or table.x_key)
        if end_labels:
            label_line_ends(fig, ax, table, end_labels)

        # Titulo, leyenda y pie comparten el margen izquierdo de la figura.
        edge = FIGURE_EDGE / FIGURE_WIDTH
        fig.text(
            edge,
            1 - FIGURE_EDGE / height,
            "\n".join(title_lines),
            ha="left",
            va="top",
            fontsize=11,
            fontweight="bold",
            linespacing=1.3,
        )
        if legend_rows:
            fig.legend(
                *ax.get_legend_handles_labels(),
                loc="upper left",
                bbox_to_anchor=(edge, 1 - (FIGURE_EDGE + title_height + 0.06) / height),
                ncol=columns,
                borderpad=0,
                borderaxespad=0,
                handlelength=2.2,
                columnspacing=1.6,
                labelcolor=INK,
            )
        fig.text(
            edge,
            0.14 / height,
            "\n".join(footer_lines),
            ha="left",
            va="bottom",
            fontsize=7,
            color=INK_SECONDARY,
            linespacing=1.5,
        )

        directory = os.path.dirname(out_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        # Sin la version de matplotlib en los metadatos, regenerar la misma
        # figura no cambia el archivo.
        extension = os.path.splitext(out_path)[1].lower()
        metadata = {".png": {"Software": None}, ".svg": {"Date": None}}.get(extension)
        fig.savefig(out_path, dpi=200, metadata=metadata)
        plt.close(fig)


def parse_arguments(argv):
    parser = argparse.ArgumentParser(
        description="Grafica un CSV del arnes de benchmarks.",
        epilog="Sin --out la figura queda junto al CSV, con su mismo nombre.",
    )
    parser.add_argument("csv", help="CSV escrito por un benchmark con --csv")
    parser.add_argument(
        "--view",
        choices=("time", "speedup", "scaling"),
        default="time",
        help="time: mediana y dispersion; speedup: veces mas rapida que --baseline; "
        "scaling: veces mas rapida que el primer punto de la misma serie",
    )
    parser.add_argument("--baseline", metavar="SERIE", help="serie de referencia de speedup")
    parser.add_argument("--x", metavar="CLAVE", help="parametro del eje, si hay mas de uno")
    parser.add_argument("--series", metavar="A,B", help="series a dibujar; por defecto, todas")
    parser.add_argument("--title", help="titulo; por defecto, el nombre del benchmark")
    parser.add_argument("--xlabel", help="rotulo del eje; por defecto, el nombre del parametro")
    parser.add_argument("--out", metavar="ARCHIVO", help="figura a escribir (.png, .svg, .pdf)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_arguments(argv)
    try:
        table = build_table(read_rows(args.csv), args.x)
        if args.view == "speedup":
            if not args.baseline:
                raise PlotError("--view speedup necesita --baseline SERIE")
            table = speedup_table(table, args.baseline)
        elif args.baseline:
            raise PlotError("--baseline solo se usa con --view speedup")
        if args.series:
            table = select_series(table, args.series.split(","))
        baseline = args.baseline
        if args.view == "scaling":
            table = scaling_table(table)
            baseline = f"{table.x_key}={format_number(table.series[0].points[0].x)}"
        out_path = args.out or default_output(args.csv, args.view)
        draw(table, args.view, out_path, args.title, args.xlabel, baseline)
    except PlotError as error:
        print(f"plot.py: {error}", file=sys.stderr)
        return 1
    points = sum(len(entry.points) for entry in table.series)
    print(f"{out_path}: {len(table.series)} series, {points} puntos")
    return 0


if __name__ == "__main__":
    sys.exit(main())
