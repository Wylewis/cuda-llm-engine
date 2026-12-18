"""Resume lo que grabo Nsight Systems: cuanto trabajo la tarjeta y cuanto espero.

    python3 bench/nsys_summary.py --csv timeline.csv --events timeline_events.csv \\
        CAPTURA [CAPTURA ...]

Cada CAPTURA es lo que deja bench/timeline.sh de un programa: los tiempos que escribio
sin perfilar (CAPTURA.csv) y perfilado (CAPTURA_profiled.csv), y lo que grabo nsys
(CAPTURA.sqlite). Ese programa marca cada corrida con un rango llamado "<variante>
clients=<n>", y dentro de ella cada `prefill` y cada `decode`.

De cada fase se escribe la mediana del total, de los kernels, de las copias y de lo
que la tarjeta paso sin nada que hacer, y en que kernels se fue el tiempo. Los kernels
se asignan al rango que los lanzo, no al momento en que corrieron. Los tiempos de los
dos programas van tambien, con nsys=off y nsys=on: la diferencia es lo que cuesta mirar.
En --events va la corrida mediana completa en rangos, y un decode mediano con cada
kernel, para dibujarlos.

Solo usa la biblioteca estandar.
"""

import argparse
import bisect
import csv
import re
import sqlite3
import statistics
import sys
from collections import Counter, defaultdict, namedtuple

WINDOW = re.compile(r"^(engine|eager|compiled) clients=(\d+)$")
PHASES = ("prefill", "decode")
FIELDS = (
    "benchmark,variant,params,runs,iterations,min_us,q1_us,median_us,q3_us,max_us,"
    "backend,device,cuda,driver,cpu,threads,compiler,build"
).split(",")
EVENT_FIELDS = ("model", "variant", "clients", "view", "kind", "name", "start_us", "end_us")

Range = namedtuple("Range", "name start end thread")
Work = namedtuple("Work", "kind name start end launched thread")


def rows_of(database, table, columns):
    """Las filas de una tabla, o ninguna: nsys no crea las que quedarian vacias."""
    names = {name for (name,) in database.execute("SELECT name FROM sqlite_master")}
    if table not in names:
        return []
    return database.execute(f"SELECT {', '.join(columns)} FROM {table}").fetchall()


def read_capture(path):
    """Los rangos y los trabajos de la tarjeta, cada uno en orden. Tiempos en ns."""
    try:
        # Solo lectura: sin esto, abrir un archivo que no esta crearia uno vacio.
        database = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        ranges = rows_of(database, "NVTX_EVENTS", ("text", "textId", "start", "end", "globalTid"))
    except sqlite3.Error as error:
        sys.exit(f"{path} no es una captura de nsys: {error}")
    if not ranges:
        # Pasa si nsys no pudo escribir la captura: sin rangos no hay nada que resumir.
        sys.exit(f"{path} no tiene rangos de NVTX")
    strings = dict(rows_of(database, "StringIds", ("id", "value")))
    ranges = [
        Range(text if text is not None else strings.get(text_id), start, end, thread)
        for text, text_id, start, end, thread in ranges
        if end is not None
    ]
    calls = {
        correlation: (start, thread)
        for correlation, start, thread in rows_of(
            database, "CUPTI_ACTIVITY_KIND_RUNTIME", ("correlationId", "start", "globalTid")
        )
    }
    works = []
    for name, start, end, correlation in rows_of(
        database, "CUPTI_ACTIVITY_KIND_KERNEL", ("shortName", "start", "end", "correlationId")
    ):
        works.append(Work("kernel", strings[name], start, end, *calls[correlation]))
    # Una copia y un borrado de memoria son lo mismo para esto: la tarjeta
    # mueve bytes y no calcula.
    for kind in ("MEMCPY", "MEMSET"):
        for start, end, correlation in rows_of(
            database, f"CUPTI_ACTIVITY_KIND_{kind}", ("start", "end", "correlationId")
        ):
            works.append(Work("copy", kind.lower(), start, end, *calls[correlation]))
    return sorted(ranges, key=lambda r: r.start), sorted(works, key=lambda w: w.launched)


def inside(items, outer, when, same_thread=True):
    """Los de `items`, ordenados por `when`, que empiezan dentro de `outer`."""
    first = bisect.bisect_left(items, outer.start, key=when)
    last = bisect.bisect_right(items, outer.end, key=when)
    return [item for item in items[first:last] if not same_thread or item.thread == outer.thread]


def busy(works, kind):
    """Cuanto tiempo hubo al menos un trabajo de ese tipo: si dos se pisan, cuenta una vez."""
    total, until = 0, 0
    for work in sorted((w for w in works if w.kind == kind), key=lambda w: w.start):
        total += max(0, work.end - max(work.start, until))
        until = max(until, work.end)
    return total


def middle(items, size):
    """El de tamano mediano."""
    ordered = sorted(items, key=size)
    return ordered[len(ordered) // 2]


class Summary:
    def __init__(self):
        self.rows = []
        self.events = []

    def add(self, base, params, samples):
        times = [sample / 1e3 for sample in samples]
        quartiles = [times[0]] * 3
        if len(times) > 1:
            quartiles = statistics.quantiles(times, n=4, method="inclusive")
        values = [min(times), *quartiles, max(times)]
        row = dict(base, params=params, runs=len(times), iterations=1)
        row.update(zip(FIELDS[5:10], (f"{value:.4f}" for value in values)))
        self.rows.append(row)

    def capture(self, prefix):
        measured = {}
        for profiler, path in (("off", f"{prefix}.csv"), ("on", f"{prefix}_profiled.csv")):
            with open(path, encoding="utf-8", newline="") as file:
                for row in csv.DictReader(file):
                    clients = re.search(r"clients=(\d+)", row["params"]).group(1)
                    measured[row["variant"], int(clients)] = row
                    self.rows.append(dict(row, params=f"{row['params']} nsys={profiler}"))
        ranges, works = read_capture(f"{prefix}.sqlite")
        windows = defaultdict(list)
        for item in ranges:
            match = WINDOW.match(item.name or "")
            if match:
                windows[match.group(1), int(match.group(2))].append(item)
        for (variant, clients), runs in windows.items():
            base = measured[variant, clients]
            self.case(base, variant, clients, runs, ranges, works)

    def case(self, base, variant, clients, runs, ranges, works):
        params = base["params"]
        model = re.search(r"d_model=(\d+)", params).group(1)

        def started(item):
            return item.start

        def launched(work):
            return work.launched

        # Las fases y los trabajos de cada corrida. El hilo del servidor no es
        # el que abre el rango de la corrida, asi que ahi valen todos los hilos.
        phases = [inside(ranges, run, started, same_thread=False) for run in runs]
        groups = {"total": [(run, inside(works, run, launched, False)) for run in runs]}
        for phase in PHASES:
            groups[phase] = [
                (item, inside(works, item, launched))
                for found in phases
                for item in found
                if item.name == phase
            ]
        for phase, spans in groups.items():
            if not spans:
                continue
            launches = statistics.median(sum(w.kind == "kernel" for w in inner) for _, inner in spans)
            label = f"{params} phase={phase} kernels={launches:g}"
            parts = defaultdict(list)
            by_name, counts = defaultdict(list), Counter()
            for span, inner in spans:
                kernels, copies = busy(inner, "kernel"), busy(inner, "copy")
                parts["total"].append(span.end - span.start)
                parts["kernels"].append(kernels)
                parts["copies"].append(copies)
                parts["idle"].append(span.end - span.start - kernels - copies)
                sums = defaultdict(int)
                for work in inner:
                    if work.kind == "kernel":
                        sums[work.name] += work.end - work.start
                        counts[work.name] += 1
                for name, total in sums.items():
                    by_name[name].append(total)
            for part, samples in parts.items():
                self.add(base, f"{label} part={part}", samples)
            if phase == "decode":
                longest = sorted(by_name, key=lambda name: -sum(by_name[name]))
                for name in longest[:8]:
                    count = counts[name] / len(spans)
                    # En `params` los valores no llevan espacios.
                    kernel = name.replace(" ", "_")
                    self.add(base, f"{label} kernel={kernel} launches={count:g}", by_name[name])

        def keep(view, origin, kind, name, start, end):
            times = (f"{(time - origin) / 1e3:.3f}" for time in (start, end))
            self.events.append((model, variant, clients, view, kind, name, *times))

        def length(item):
            return item.end - item.start

        run = middle(runs, length)
        for item in phases[runs.index(run)]:
            if item.name in PHASES + ("tokenize",):
                keep("run", run.start, "range", item.name, item.start, item.end)
        keep("run", run.start, "range", "total", run.start, run.end)
        if groups["decode"]:
            step, inner = middle(groups["decode"], lambda pair: length(pair[0]))
            keep("decode", step.start, "range", "decode", step.start, step.end)
            for item in inside(ranges, step, started):
                if item.name == "sample":
                    keep("decode", step.start, "range", "sample", item.start, item.end)
            for work in sorted(inner, key=lambda w: w.start):
                keep("decode", step.start, work.kind, work.name, work.start, work.end)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("captures", nargs="+", metavar="CAPTURA")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--events", required=True)
    options = parser.parse_args()
    summary = Summary()
    for capture in options.captures:
        summary.capture(capture)
    with open(options.csv, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary.rows)
    with open(options.events, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(EVENT_FIELDS)
        writer.writerows(summary.events)
    print(f"{options.csv}: {len(summary.rows)} filas; {options.events}: {len(summary.events)}")


if __name__ == "__main__":
    main()
