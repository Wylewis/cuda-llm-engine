"""Ubica los kernels del motor en el roofline de la tarjeta.

    python3 bench/roofline.py --csv roofline.csv CAPTURA [CAPTURA ...]

Cada CAPTURA es lo que deja bench/nsys_profile.sh de roofline_bench. Los techos salen de
la corrida sin perfilar. El tiempo de cada kernel, de la perfilada: es lo que tardo en
la tarjeta, sin lo que cuesta lanzarlo.

Las operaciones y los bytes se cuentan aqui, porque ncu, que los mediria, no funciona en
WSL2. Se cuentan sumas y productos. Los bytes son los que la operacion no puede evitar:
leer una vez cada dato y escribir una vez cada resultado. Asi la distancia al techo dice
cuanto le falta a un kernel para ser el mejor posible, aunque lea de mas.

En el CSV va una fila por operacion y pasada, con la suma de todas sus veces. Solo usa la
biblioteca estandar.
"""

import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

# Importar los scripts no debe dejar __pycache__ dentro del repo.
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import nsys_summary  # noqa: E402

FLOAT = 4


def linear(rows, inputs, outputs, adds=False):
    """(operaciones, bytes). Con `adds`, suma el resultado a lo que habia."""
    moved = inputs * outputs + rows * inputs + rows * outputs * (2 if adds else 1)
    return 2 * rows * inputs * outputs, FLOAT * moved


def attention(sequences, rows, context, width):
    """`rows` consultas nuevas en cada secuencia, que miran `context` posiciones al final."""
    first = context - rows
    pairs = sum(range(first + 1, context + 1))
    # Por par y por dimension: un producto y una suma para el puntaje, y otros dos
    # para mezclar el valor.
    operations = 4 * sequences * pairs * width
    return operations, FLOAT * sequences * (2 * context * width + 2 * rows * width)


def layer_norm(rows, width):
    """La media, la varianza y el resultado: 1 + 3 + 4 operaciones por valor."""
    return 8 * rows * width, FLOAT * (2 * rows * width + 2 * width)


def causal_conv(rows, width, conv_width):
    moved = 3 * rows * width + (conv_width + 1) * width
    return rows * width * (2 * conv_width + 1), FLOAT * moved


def operations_of(config):
    """Lo que lanza una pasada, en orden: (operacion, comienzo del nombre del kernel, cuenta).

    Es el orden de GpuEngine::run y GpuEngine::run_batch. Lo que no tiene operacion
    mueve datos o elige el token, y no va en el roofline.
    """
    d, rows, context = config["d_model"], config["rows"], config["context"]
    decode = config["phase"] == "decode"
    sequences, new = (rows, 1) if decode else (1, rows)
    norm = ("layer_norm", "layer_norm", layer_norm(rows, d))
    layer = [
        norm,
        ("causal_conv", "causal_conv", causal_conv(rows, d, config["conv_width"])),
        # En el paso de decode la convolucion actualiza su historial ella misma.
        *([] if decode else [(None, "shift_history", None)]),
        norm,
        ("linear", "linear", linear(rows, d, 3 * d)),
        (None, "store_keys_values", None),
        ("attention", "attention", attention(sequences, new, context, d)),
        ("linear", "linear", linear(rows, d, d, adds=True)),
        norm,
        ("linear", "linear", linear(rows, d, 4 * d)),
        ("linear", "linear", linear(rows, 4 * d, d, adds=True)),
    ]
    # Del prompt solo hacen falta los logits de la ultima posicion.
    last = rows if decode else 1
    return [
        (None, "embed", None),
        *(layer * config["layers"]),
        ("layer_norm", "layer_norm", layer_norm(last, d)),
        ("linear", "linear", linear(last, d, config["vocab"])),
        (None, "sample", None),
    ]


def parse(params):
    pairs = dict(part.split("=") for part in params.split())
    return {key: int(value) if value.isdigit() else value for key, value in pairs.items()}


def passes(prefix):
    """Por pasada, los parametros y las sumas de cada operacion en cada corrida."""
    ranges, works = nsys_summary.read_capture(f"{prefix}.sqlite")
    result = defaultdict(lambda: defaultdict(list))
    counts = {}
    for window in ranges:
        if not (window.name or "").startswith("d_model="):
            continue
        expected = operations_of(parse(window.name))
        kernels = [
            work
            for work in nsys_summary.inside(works, window, lambda work: work.launched)
            if work.kind == "kernel"
        ]
        if len(kernels) != len(expected):
            sys.exit(f"{window.name}: {len(kernels)} kernels y se esperaban {len(expected)}")
        times = defaultdict(int)
        totals = defaultdict(lambda: [0, 0, 0])
        for kernel, (operation, name, count) in zip(kernels, expected):
            if not kernel.name.startswith(name):
                sys.exit(f"{window.name}: corrio {kernel.name} y se esperaba {name}")
            if operation is not None:
                times[operation] += kernel.end - kernel.start
                for index, value in enumerate((1, *count)):
                    totals[operation][index] += value
        for operation, spent in times.items():
            result[window.name][operation].append(spent / 1e3)
        counts[window.name] = totals
    return result, counts


def rows_of(prefix):
    with open(f"{prefix}.csv", encoding="utf-8", newline="") as file:
        measured = list(csv.DictReader(file))
    rows = [row for row in measured if row["variant"] != "pass"]
    base = {row["params"]: row for row in measured if row["variant"] == "pass"}
    result, counts = passes(prefix)
    for params, operations in result.items():
        for operation, samples in operations.items():
            launches, flops, moved = counts[params][operation]
            quartiles = [samples[0]] * 3
            if len(samples) > 1:
                quartiles = statistics.quantiles(samples, n=4, method="inclusive")
            values = (min(samples), *quartiles, max(samples))
            row = dict(base[params], variant=operation, runs=len(samples), iterations=1)
            row["params"] = f"{params} launches={launches} flops={flops} bytes={moved}"
            row.update(zip(nsys_summary.FIELDS[5:10], (f"{value:.4f}" for value in values)))
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("captures", nargs="+", metavar="CAPTURA")
    parser.add_argument("--csv", required=True)
    options = parser.parse_args()
    # Los techos son de la tarjeta y no del modelo: quedan los de la primera captura.
    rows = {}
    for capture in options.captures:
        for row in rows_of(capture):
            rows.setdefault((row["variant"], row["params"]), row)
    with open(options.csv, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, nsys_summary.FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows.values())
    print(f"{options.csv}: {len(rows)} filas")


if __name__ == "__main__":
    main()
