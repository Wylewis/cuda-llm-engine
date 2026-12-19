"""Arma report/report.pdf: los capitulos de esta carpeta y las tablas que salen de
los CSV de results/.

    pip install typst
    python3 report/build.py
    python3 report/build.py --tabla pytorch    escribe una sola tabla
    python3 report/build.py --maquina colab_t4 --tabla pytorch
                                               la misma, con los datos de results/colab_t4

Necesita pandoc 3.1.2 o mas nuevo, que es el que sabe escribir Typst: el del PATH o,
si es mas viejo, el de pip install pypandoc-binary. En los capitulos, una linea {{tabla NOMBRE}} se
reemplaza por la tabla de ese nombre, que arma una funcion de aqui: ningun
numero de una tabla se copia a mano.
"""

import argparse
import csv
import hashlib
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parent
MACHINE = "rtx3060ti"
REPOSITORY = "https://github.com/Wylewis/cuda-llm-engine/blob/main/"


def data_file(name, *others):
    """El CSV de ese nombre en la carpeta de la maquina, o el primero de `others` que este.

    Algunos CSV son la misma medicion repetida en otra ocasion; quien mide todo de una
    vez tiene uno solo.
    """
    folder = ROOT / "results" / MACHINE
    paths = [folder / f"{each}.csv" for each in (name, *others)]
    return next((path for path in paths if path.exists()), paths[0])


def thread_counts(rows, variant):
    """Con cuantos hilos se midio esa variante, de menor a mayor."""
    counts = set()
    for found, params in rows:
        if found == variant:
            counts.update(int(value) for key, value in params if key == "threads")
    return sorted(counts)


def load(name, *others):
    """{(variante, {parametros}): mediana en microsegundos} de un CSV."""
    rows = {}
    path = data_file(name, *others)
    with open(path, encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            params = frozenset(
                tuple(part.split("=", 1)) for part in row["params"].split() if "=" in part
            )
            rows[row["variant"], params] = float(row["median_us"])
    return rows


def median(rows, variant, /, **params):
    return rows[variant, frozenset((key, str(value)) for key, value in params.items())]


def best_cpu(rows, /, **params):
    """La forma mas rapida de CPU que se midio: un hilo, o la mejor cantidad."""
    wanted = {(key, str(value)) for key, value in params.items()}
    return min(
        us
        for (variant, found), us in rows.items()
        if variant in ("cpu_opt", "cpu_mt")
        and {pair for pair in found if pair[0] != "threads"} == wanted
    )


def number(value, digits=3):
    """Con cifras significativas, coma decimal y los miles separados."""
    # Primero se redondea: 0,9996 con tres cifras es 1,00 y no 1,000.
    rounded = float(f"{value:.{digits - 1}e}")
    decimals = 0 if value == 0 else max(0, digits - 1 - math.floor(math.log10(abs(rounded))))
    text = f"{value:,.{decimals}f}"
    return text.replace(",", " ").replace(".", ",")


def whole(value):
    """Un entero con los miles separados."""
    return f"{round(value):,}".replace(",", "\u00a0")


def size(count):
    """Una cantidad de bytes, en la unidad que deja menos ceros."""
    return f"{number(count / 1e6)} MB" if count >= 1e6 else f"{number(count / 1e3)} KB"


def duration(us):
    for limit, scale, unit in ((999.5, 1, "µs"), (999.5e3, 1e3, "ms")):
        if us < limit:
            return f"{number(us / scale)} {unit}"
    return f"{number(us / 1e6)} s"


def times(value):
    return number(value, 3 if value >= 10 else 2) + " veces"


def table(header, rows, left=1):
    """`left` columnas alineadas a la izquierda; las demas, a la derecha."""
    align = [":---" if i < left else "---:" for i in range(len(header))]
    lines = [header, align, *rows]
    return "\n".join("| " + " | ".join(str(cell) for cell in line) + " |" for line in lines)


def table_summary():
    prefill, decode = load("gpu_prefill_opt"), load("gpu_decode_opt")
    old_decode = load("decode_opt")
    train, gpu_train = load("bpe_threads"), load("gpu_bpe")
    sampling = load("gpu_sampling")
    rows = []

    def add(name, direct, cpu, naive, opt):
        rows.append(
            [name, duration(direct), duration(cpu), duration(naive) if naive else "—"]
            + [duration(opt), times(cpu / opt)]
        )

    for tokens in (32, 256):
        add(
            f"Primer token, prompt de {tokens}",
            median(prefill, "cpu_seq", tokens=tokens),
            best_cpu(prefill, tokens=tokens),
            median(prefill, "gpu_naive", tokens=tokens),
            median(prefill, "gpu_opt", tokens=tokens),
        )
    for context in (64, 255):
        add(
            f"Un token más, contexto {context}",
            median(old_decode, "cpu_seq", context=context),
            median(decode, "cpu_opt", context=context),
            median(decode, "gpu_naive", context=context),
            median(decode, "gpu_opt", context=context),
        )
    add(
        "Elegir 64 tokens con top-p",
        median(sampling, "cpu_sorted", mode="top_p", rows=64),
        median(sampling, "cpu_heap_e2e", mode="top_p", rows=64),
        None,
        median(sampling, "gpu_e2e", mode="top_p", rows=64),
    )
    add(
        "Aprender 768 merges",
        median(train, "train_cpu_seq", merges=768, threads=1),
        min(
            median(train, "train_cpu_mt", merges=768, threads=n)
            for n in thread_counts(train, "train_cpu_mt")
        ),
        median(gpu_train, "train_gpu_recount", merges=768),
        median(gpu_train, "train_gpu_update", merges=768),
    )
    header = ["", "CPU directa", "Mejor CPU", "GPU, primera versión", "GPU optimizada"]
    return table([*header, "Contra la mejor CPU"], rows)


STEPS = ("gpu_naive", "gpu_linear", "gpu_layer_norm", "gpu_attention", "gpu_opt")
STEP_NAMES = ("Primera versión", "+ lineal", "+ LayerNorm", "+ atención", "+ menos lanzamientos")


def table_prefill():
    data = load("gpu_prefill_opt")
    rows = []
    for tokens in (1, 8, 32, 64, 128, 256):
        cpu = best_cpu(data, tokens=tokens)
        steps = [median(data, step, tokens=tokens) for step in STEPS]
        rows.append(
            [tokens, duration(cpu), *map(duration, steps), times(cpu / steps[-1])]
        )
    return table(["Tokens", "Mejor CPU", *STEP_NAMES, "Contra la CPU"], rows, left=0)


def table_decode():
    data = load("gpu_decode_opt")
    rows = []
    for context in (1, 64, 255):
        cpu = median(data, "cpu_opt", context=context)
        steps = [median(data, step, context=context) for step in STEPS]
        rows.append(
            [context, duration(cpu), *map(duration, steps), times(cpu / steps[-1])]
        )
    return table(["Contexto", "CPU, un hilo", *STEP_NAMES, "Contra la CPU"], rows, left=0)


def table_linear():
    data = load("gpu_linear")
    shapes = {"fc1": (256, 1024), "fc2": (1024, 256), "big": (1024, 4096)}
    variants = ("naive", "warp", "tiled", "registers")
    cases = [("fc1", 1), ("fc1", 64), ("fc1", 256), ("fc2", 1), ("fc2", 256)]
    cases += [("big", 1), ("big", 64), ("big", 2048)]
    rows = []
    for shape, count in cases:
        width, out = shapes[shape]
        us = [median(data, variant, shape=shape, rows=count) for variant in variants]
        # Una multiplicacion y una suma por peso y por fila.
        gflops = 2 * count * width * out / (min(us) * 1e3)
        rows.append(
            [f"{whole(width)} a {whole(out)}", whole(count), *map(duration, us)]
            + [times(us[0] / min(us)), whole(gflops)]
        )
    header = ["Capa", "Filas", "Primera versión", "`warp`", "`tiled`", "`registers`"]
    return table([*header, "Mejora", "GFLOP/s"], rows)


def table_crossover():
    """Desde cuantas filas le gana cada kernel a la mejor CPU, y por cuanto con 256."""
    best = {}
    for (variant, params), us in load("gpu_crossover").items():
        pairs = dict(params)
        series = variant if variant.startswith("gpu") else "cpu"
        curve = best.setdefault((pairs["d_model"], pairs["kernel"], series), {})
        rows_count = int(pairs["rows"])
        curve[rows_count] = min(us, curve.get(rows_count, us))
    names = (
        ("linear_qkv", "Lineal de consultas, claves y valores"),
        ("linear_proj", "Lineal de salida de la atención"),
        ("linear_fc1", "Lineal que abre el MLP, con GELU"),
        ("linear_fc2", "Lineal que cierra el MLP"),
        ("linear_logits", "Lineal de los logits"),
        ("attention", "Atención"),
        ("layer_norm", "LayerNorm"),
        ("causal_conv", "Convolución"),
        ("embed", "Embeddings"),
    )

    def since(cpu, gpu):
        """La menor cantidad desde la que gana en todas las que siguen."""
        first = "nunca"
        for count in sorted(gpu, reverse=True):
            if gpu[count] >= cpu[count]:
                break
            first = whole(count)
        return first

    rows = []
    for model, name in (("256", "Entrenado"), ("1024", "Grande")):
        for kernel, title in names:
            cpu = best[model, kernel, "cpu"]
            row = [name, title]
            for series in ("gpu_opt", "gpu_opt_e2e"):
                gpu = best[model, kernel, series]
                row += [since(cpu, gpu), number(cpu[256] / gpu[256], 2)]
            rows.append([*row[:2], row[2], row[4], row[3], row[5]])
    header = ["Modelo", "Operación", "Gana desde, sola", "Gana desde, con copias"]
    return table([*header, "Veces con 256 filas, sola", "Con copias"], rows, left=2)


def table_attention():
    data = load("gpu_attention_opt")
    rows = []
    cases = ((256, 0, 64), (256, 0, 256), (1024, 0, 512), (1024, 0, 2048), (1024, 128, 2048))
    for d_model, window, tokens in cases:
        case = {"d_model": d_model, "window": window, "tokens": tokens}
        naive = median(data, "gpu_naive", **case)
        fused = min(median(data, "gpu_fused", **case), median(data, "gpu_split", **case))
        heads = 4 if d_model == 256 else 16
        rows.append(
            [whole(d_model), window or "no", whole(tokens)]
            + [duration(naive), duration(fused), times(naive / fused)]
            + [size(4 * heads * tokens * tokens)]
        )
    header = ["`d_model`", "Ventana", "Posiciones", "Tres kernels", "Uno solo", "Mejora"]
    return table([*header, "Matriz que ya no se guarda"], rows, left=0)


def table_batch():
    data = load("gpu_batch")
    rows = []
    for batch in (1, 4, 16, 64, 128):
        cells = [batch]
        for context in (32, 255):
            together = median(data, "gpu_batch", batch=batch, context=context)
            alone = median(data, "gpu_one_by_one", batch=batch, context=context)
            cells += [
                duration(together),
                whole(1e6 * batch / together),
                times(alone / together),
            ]
        # Claves, valores e historial de la convolucion de las 6 capas.
        cells.append(size(batch * (2 * 256 + 3) * 256 * 6 * 4))
        rows.append(cells)
    header = ["Secuencias", "Paso, contexto 32", "Tokens/s", "Contra de a una"]
    header += ["Paso, contexto 255", "Tokens/s", "Contra de a una", "KV caches"]
    return table(header, rows, left=0)


def server_row(data, clients, slots, name="gpu"):
    case = {"clients": clients, "slots": slots}
    cells = [clients, slots, whole(1e6 / median(data, f"{name}_per_token", **case))]
    for field in ("queue_p50", "first_token_p50", "total_p50", "total_p95"):
        cells.append(duration(median(data, f"{name}_{field}", **case)))
    return cells


SERVER_HEADER = ["Clientes", "Lugares", "Tokens/s", "Cola, mitad", "Primer token, mitad"]
SERVER_HEADER += ["Total, mitad", "Total, 95 %"]


def table_server():
    data = load("server")
    rows = [server_row(data, n, n) for n in (1, 4, 16, 64)]
    rows += [server_row(data, 64, slots) for slots in (1, 4, 16)]
    return table(SERVER_HEADER, rows, left=0)


def table_large():
    cpu, gpu = load("scale_first", "scale"), load("scale")
    model = {"d_model": 1024, "layers": 12, "window": 0}
    rows = []
    cases = [("prefill", "tokens", n, f"Primer token, prompt de {whole(n)}") for n in (32, 512, 2048)]
    cases += [("decode", "context", n, f"Un token más, contexto {whole(n)}") for n in (32, 2047)]
    for what, key, count, name in cases:
        case = {**model, key: count}
        fastest = min(
            us
            for (variant, params), us in cpu.items()
            if variant in (f"{what}_cpu_opt", f"{what}_cpu_mt")
            and {(k, str(v)) for k, v in case.items()} <= params
        )
        naive, opt = (median(gpu, f"{what}_{v}", **case) for v in ("gpu_naive", "gpu_opt"))
        rows.append([name, duration(fastest), duration(naive), duration(opt), times(fastest / opt)])
    return table(
        ["", "Mejor CPU", "GPU, primera versión", "GPU optimizada", "Contra la CPU"], rows
    )


# Cada caso de bench_torch.py con los parametros del mismo caso en el motor.
SCENARIOS = (
    ("S1", "Un token más, modelo entrenado", "batch 1, context 32", "batch=1 context=32"),
    ("S1", "Un token más, modelo entrenado", "batch 1, context 256", "batch=1 context=256"),
    ("S2", "Un token más, modelo grande", "batch 1, context 2048", "batch=1 context=2048"),
    ("S2", "Un token más, modelo grande", "batch 16, context 2048", "batch=16 context=2048"),
    ("S3", "Primer token, modelo grande", "prompt 512", "tokens=512"),
    ("S3", "Primer token, modelo grande", "prompt 2048", "tokens=2048"),
    ("S4", "Atención completa", "N 512, full causal", "tokens=512 window=0"),
    ("S4", "Atención completa", "N 1024, full causal", "tokens=1024 window=0"),
    ("S4", "Atención completa", "N 2048, full causal", "tokens=2048 window=0"),
    ("S4", "Atención con ventana de 128", "N 512, window 128", "tokens=512 window=128"),
    ("S4", "Atención con ventana de 128", "N 1024, window 128", "tokens=1024 window=128"),
    ("S4", "Atención con ventana de 128", "N 2048, window 128", "tokens=2048 window=128"),
    ("S5", "Elegir con top-p", "top-p 0.9, vocab 1024, batch 1", "batch=1"),
    ("S5", "Elegir con top-p", "top-p 0.9, vocab 1024, batch 64", "batch=64"),
    ("S6", "Aprender 768 merges", "HF tokenizers BPE, vocab 1024, 22.1 MB", "merges=768"),
    (
        "S7",
        "Servidor con 16 clientes",
        "16 clients, prompt 64, 64 new tokens",
        "clients=16 prompt=64 generated=64",
    ),
)

CASE_NAMES = {
    "batch": "lote",
    "context": "contexto",
    "tokens": "largo",
}


def load_torch(name):
    """{(escenario, caso, modo): mediana} de un CSV de bench_torch.py."""
    with open(data_file(name), encoding="utf-8", newline="") as file:
        return {
            (row["scenario"], row["case"], row["mode"]): float(row["median"])
            for row in csv.DictReader(file)
        }


def scoreboard():
    """Una fila por caso: los tiempos en microsegundos, los de S7 por token."""
    engine, torch = load("scoreboard"), load_torch("torch_scoreboard")
    rows = []
    for scenario, name, case, params in SCENARIOS:
        pairs = dict(part.split("=") for part in params.split())
        # bench_torch.py da milisegundos y, en S7, tokens por segundo.
        as_us = (lambda value: 1e6 / value) if scenario == "S7" else (lambda value: 1e3 * value)
        times_us = {
            mode: as_us(torch[scenario, case, mode])
            for mode in ("eager", "compiled", "cpu")
            if (scenario, case, mode) in torch
        }
        size = {"S6": "22,1 MB de texto", "S7": "prompt 64, 64 nuevos"}.get(scenario) or ", ".join(
            f"{CASE_NAMES[key]} {whole(int(value))}"
            for key, value in pairs.items()
            if key in CASE_NAMES
        )
        rows.append(
            {
                "scenario": scenario,
                "name": name,
                "size": size,
                "engine": median(engine, "engine", scenario=scenario, **pairs),
                "torch": times_us.get("eager", times_us.get("cpu")),
                "compiled": times_us.get("compiled"),
            }
        )
    return rows


def table_torch():
    """La tabla de escenarios: el motor, PyTorch tal cual y compilado."""
    rows = []
    for row in scoreboard():
        show = duration
        if row["scenario"] == "S7":
            show = lambda us: whole(1e6 / us) + " tokens/s"  # noqa: E731
        theirs = [row["torch"], row["compiled"] or math.inf]
        rows.append(
            [row["scenario"], row["name"], row["size"], show(row["engine"]), show(row["torch"])]
            + [show(row["compiled"]) if row["compiled"] else "—"]
            + [number(row["torch"] / row["engine"], 2), number(min(theirs) / row["engine"], 2)]
        )
    header = ["", "Qué se mide", "Tamaño", "Motor", "PyTorch", "Compilado"]
    return table([*header, "PyTorch / motor", "El mejor de los dos / motor"], rows, left=3)


def table_main():
    """La tabla principal: la CPU, la GPU y PyTorch en los mismos casos."""
    cpu, engine = load("scoreboard_cpu"), load("scoreboard")
    torch_gpu, torch_cpu = load_torch("torch_scoreboard"), load_torch("torch_cpu")
    rows = []
    for scenario, name, case, params in SCENARIOS:
        if scenario not in ("S1", "S2", "S3", "S7"):
            continue
        pairs = dict(part.split("=") for part in params.split())
        wanted = {("scenario", scenario), *pairs.items()}
        with_threads = [
            us for (variant, found), us in cpu.items() if variant == "cpu_mt" and wanted <= found
        ]
        times_us = [
            median(cpu, "cpu_seq", scenario=scenario, **pairs),
            min(with_threads),
            median(engine, "engine", scenario=scenario, **pairs),
        ]
        show = duration
        if scenario == "S7":
            # Los nuestros son microsegundos por token y los de PyTorch, tokens por segundo.
            times_us += [1e6 / torch[scenario, case, "eager"] for torch in (torch_cpu, torch_gpu)]
            show = lambda us: whole(1e6 / us) + " tokens/s"  # noqa: E731
        else:
            times_us += [1e3 * torch[scenario, case, "eager"] for torch in (torch_cpu, torch_gpu)]
        size = "prompt 64, 64 nuevos" if scenario == "S7" else ", ".join(
            f"{CASE_NAMES[key]} {whole(int(value))}" for key, value in pairs.items()
        )
        rows.append([name, size, *(show(us) for us in times_us)])
    header = ["", "Tamaño", "CPU, un hilo", "CPU, con hilos", "GPU", "PyTorch en CPU"]
    return table([*header, "PyTorch en GPU"], rows, left=2)


def table_torch_kernels():
    ours, torch = load("gpu_linear_cool", "gpu_linear"), load("torch_kernels")
    rows = []
    names = {"fc1": "256 a 1\u00a0024", "fc2": "1\u00a0024 a 256", "big": "1\u00a0024 a 4\u00a0096"}
    for shape, count in (("fc1", 1), ("fc1", 256), ("fc2", 1), ("fc2", 256), ("big", 1), ("big", 2048)):
        case = {"shape": shape, "rows": count}
        best = min(median(ours, v, **case) for v in ("warp", "tiled", "registers"))
        theirs = median(torch, "torch_linear", **case)
        width, out = {"fc1": (256, 1024), "fc2": (1024, 256), "big": (1024, 4096)}[shape]
        flop = 2 * count * width * out
        rows.append(
            [names[shape], whole(count), duration(best), duration(theirs), number(theirs / best, 2)]
            + [whole(flop / best / 1e3), whole(flop / theirs / 1e3)]
        )
    header = ["Capa lineal", "Filas", "Motor", "PyTorch", "PyTorch / motor"]
    return table([*header, "Motor, GFLOP/s", "PyTorch, GFLOP/s"], rows)


def table_timeline():
    """Lo que grabo nsys en una corrida entera, y lo que tarda sin nsys mirando."""
    data = load("timeline")
    names = {"engine": "Este motor", "eager": "PyTorch", "compiled": "PyTorch, compilado"}

    def find(variant, **wanted):
        """Los parametros y la mediana de la unica fila que tiene esos parametros."""
        pairs = {(key, str(value)) for key, value in wanted.items()}
        ((_, params), us), = (
            item for item in data.items() if item[0][0] == variant and pairs <= item[0][1]
        )
        return dict(params), us

    rows = []
    for model, width in (("Entrenado", 256), ("Grande", 1024)):
        for clients in (1, 16):
            for variant, name in names.items():
                case = {"d_model": width, "clients": clients}
                step, _ = find(variant, **case, phase="decode", part="total")
                _, alone = find(variant, **case, nsys="off")
                total, *parts = (
                    find(variant, **case, phase="total", part=part)[1]
                    for part in ("total", "kernels", "copies", "idle")
                )
                rows.append(
                    [model, str(clients), name, duration(alone), step["kernels"]]
                    + [f"{number(100 * part / total, 2)} %" for part in parts]
                    + [f"{number(100 * (total / alone - 1), 2)} %"]
                )
    header = ["Modelo", "Secuencias", "Quién", "Sin perfilar", "Kernels por paso", "Calcula"]
    return table([*header, "Copia", "Espera", "Lo que agrega nsys"], rows, left=3)


def table_roofline():
    """Donde cae cada operacion del motor, y que parte del techo alcanza."""
    data = load("roofline")

    def per_us(wanted, key):
        return next(
            int(dict(params)[key]) / us
            for (variant, params), us in data.items()
            if variant == wanted
        )

    memory, compute = per_us("memory_read", "bytes"), per_us("multiply_add", "flops")
    names = (
        ("linear", "Capas lineales"),
        ("attention", "Atención"),
        ("layer_norm", "LayerNorm"),
        ("causal_conv", "Convolución"),
    )
    phases = (
        ("decode", "1", "Decode, 1"),
        ("decode", "16", "Decode, 16"),
        ("prefill", None, "Prefill"),
    )
    rows = []
    for model, width in (("Entrenado", "256"), ("Grande", "1024")):
        for phase, count, title in phases:
            for variant, name in names:
                wanted = {("d_model", width), ("phase", phase)}
                if count is not None:
                    wanted.add(("rows", count))
                ((_, params), us), = (
                    item for item in data.items() if item[0][0] == variant and wanted <= item[0][1]
                )
                flops, moved = (int(dict(params)[key]) for key in ("flops", "bytes"))
                ceiling = min(flops / moved * memory, compute)
                rows.append(
                    [model, title, name, number(flops / moved, 2)]
                    # Operaciones por microsegundo, entre mil: GFLOP/s.
                    + [number(value / 1e3) for value in (flops / us, ceiling)]
                    + [f"{number(100 * flops / us / ceiling, 2)} %"]
                    + ["la memoria" if ceiling < compute else "el cálculo"]
                )
    header = ["Modelo", "Fase", "Operación", "Operaciones por byte", "GFLOP/s", "Techo"]
    return table([*header, "Alcanza", "El techo lo pone"], rows, left=3)


def table_continuous():
    data = load("server")
    rows = []
    for clients in (4, 16, 64):
        case = {"clients": clients, "slots": clients}
        joined = 1e6 / median(data, "gpu_per_token", **case)
        grouped = 1e6 / median(data, "gpu_whole_batch_per_token", **case)
        rows.append([clients, whole(joined), whole(grouped), times(joined / grouped)])
    header = ["Clientes", "Entran y salen entre pasos, tokens/s"]
    return table([*header, "Esperan al lote entero, tokens/s", "Diferencia"], rows, left=0)


def table_counters():
    data = load("server_overhead")
    rows = []
    counts = thread_counts(data, "count_atomic")
    for threads in sorted({counts[0], counts[len(counts) // 2], counts[-1]}):
        cells = [threads]
        for variant in ("count_atomic", "count_mutex", "count_per_thread"):
            cells.append(f"{number(1e3 * median(data, variant, threads=threads) / threads, 2)} ns")
        rows.append(cells)
    return table(["Hilos", "Atómico", "Mutex", "Un contador por hilo"], rows, left=0)


def table_training():
    threads, gpu = load("bpe_threads"), load("gpu_bpe")
    alone = median(threads, "train_cpu_seq", merges=768, threads=1)
    encode = median(threads, "encode_cpu_seq", merges=768, threads=1)
    corpus = 22104748
    rows = [["CPU, un hilo", duration(alone), "1", f"{number(corpus / encode)} MB/s"]]
    for count in thread_counts(threads, "train_cpu_mt"):
        if count == 1:
            continue
        us = median(threads, "train_cpu_mt", merges=768, threads=count)
        encoded = median(threads, "encode_cpu_mt", merges=768, threads=count)
        rows.append(
            [f"CPU, {count} hilos", duration(us), times(alone / us)]
            + [f"{number(corpus / encoded)} MB/s"]
        )
    recount = median(gpu, "train_gpu_recount", merges=768)
    update = median(gpu, "train_gpu_update", merges=768)
    on_gpu = f"{number(corpus / median(gpu, 'encode_gpu', bytes=corpus))} MB/s"
    rows.append(["GPU, volviendo a contar", duration(recount), times(alone / recount), on_gpu])
    rows.append(["GPU, corrigiendo la tabla", duration(update), times(alone / update), on_gpu])
    return table(["", "Aprender 768 merges", "Mejora", "Codificar el corpus"], rows)


def table_tokenizers():
    """El tokenizador propio y la biblioteca tokenizers, al aprender y al codificar."""
    threads, gpu = load("bpe_threads"), load("gpu_bpe")
    library, single = load("hf_tokenizers"), load("bpe_train")
    corpus = 22104748

    def learned(variant, count):
        return [
            duration(median(library, variant, merges=merges, threads=count))
            for merges in (256, 512, 768)
        ]

    def speed(us):
        return f"{number(corpus / us)} MB/s"

    def encoded(variant, count):
        return speed(median(library, variant, bytes=corpus, threads=count))

    merges = (256, 512, 768)
    # Todos los hilos de la maquina: 16 en la del reporte.
    most = thread_counts(threads, "train_cpu_mt")[-1]
    theirs = thread_counts(library, "train_own_merges")[-1]
    ours = [duration(median(single, "cpu_seq", merges=count)) for count in merges]
    many = [duration(median(threads, "train_cpu_mt", merges=n, threads=most)) for n in merges]
    on_gpu = [duration(median(gpu, "train_gpu_update", merges=count)) for count in merges]
    one = median(threads, "encode_cpu_seq", merges=768, threads=1)
    all_threads = median(threads, "encode_cpu_mt", merges=768, threads=most)
    rows = [
        ["Este proyecto, un hilo", *ours, speed(one)],
        [f"Este proyecto, {most} hilos", *many, speed(all_threads)],
        ["Este proyecto, GPU", *on_gpu, speed(median(gpu, "encode_gpu", bytes=corpus))],
        ["`tokenizers`, un hilo", *learned("train_own_merges", 1)]
        + [encoded("encode_own_merges", 1)],
        [f"`tokenizers`, {theirs} hilos", *learned("train_own_merges", theirs)]
        + [encoded("encode_own_merges", theirs)],
        ["`tokenizers` con nuestros merges, un hilo", "—", "—", "—"]
        + [encoded("encode_same_merges", 1)],
        [f"`tokenizers` con nuestros merges, {theirs} hilos", "—", "—", "—"]
        + [encoded("encode_same_merges", theirs)],
    ]
    return table(["", "256 merges", "512 merges", "768 merges", "Codificar el corpus"], rows)


def table_sampling():
    data = load("gpu_sampling")
    rows = []
    for count in (1, 4, 16, 64):
        case = {"mode": "top_p", "rows": count}
        rows.append(
            [count]
            + [
                duration(median(data, variant, **case))
                for variant in ("cpu_sorted", "cpu_heap", "cpu_heap_e2e", "gpu", "gpu_e2e")
            ]
        )
    header = ["Filas", "CPU, ordenando", "CPU, montículo", "Bajar logits y montículo"]
    return table([*header, "Kernel de GPU", "GPU con sus copias"], rows, left=0)


TABLES = {
    "resumen": table_summary,
    "principal": table_main,
    "pytorch": table_torch,
    "pytorch_kernels": table_torch_kernels,
    "lineas_de_tiempo": table_timeline,
    "roofline": table_roofline,
    "prefill": table_prefill,
    "decode": table_decode,
    "lineal": table_linear,
    "cruces": table_crossover,
    "atencion": table_attention,
    "lote": table_batch,
    "grande": table_large,
    "servidor": table_server,
    "lote_continuo": table_continuous,
    "contadores": table_counters,
    "bpe": table_training,
    "tokenizers": table_tokenizers,
    "sampling": table_sampling,
}


def expand(text):
    return re.sub(r"^\{\{tabla (\w+)\}\}$", lambda m: TABLES[m[1]](), text, flags=re.M)


FIGURE = r"!\[([^\]]*)\]\((\.\./[^)]+)\)"


def pair_figures(text):
    """Las figuras que estan una debajo de la otra van de a dos por renglon.

    Una figura sola ocupa un tercio de pagina. pandoc no sabe ponerlas lado a lado, asi
    que ese tramo se le pasa ya escrito en Typst.
    """

    def string(value):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'

    def grid(match):
        cells = [
            f"  figure(image({string(path)}, alt: {string(caption)}, width: 100%), caption: {string(caption)}),"
            for caption, path in re.findall(FIGURE, match[0])
        ]
        lines = ["#grid(columns: (1fr, 1fr), column-gutter: 14pt, row-gutter: 8pt,", *cells, ")"]
        return "```{=typst}\n" + "\n".join(lines) + "\n```\n"

    return re.sub(rf"^{FIGURE}\n(?:\n{FIGURE}\n)+", grid, text, flags=re.M)


def pandoc():
    """Un pandoc que sepa escribir Typst. El de apt en Ubuntu 22.04 todavia no sabe."""
    found = [shutil.which("pandoc")]
    try:
        import pypandoc

        found.append(pypandoc.get_pandoc_path())
    except (ImportError, OSError):
        pass
    for path in filter(None, found):
        formats = subprocess.run([path, "--list-output-formats"], capture_output=True, text=True)
        if "typst" in formats.stdout.split():
            return path
    sys.exit("hace falta pandoc 3.1.2 o mas nuevo: pip install pypandoc-binary")


def link_to_repository(text):
    """Los enlaces a archivos, no las figuras, apuntan al repositorio."""
    return re.sub(r"(?<!!)(\[[^\]]*\]\()\.\./", lambda m: m[1] + REPOSITORY, text)


def source():
    """El reporte entero en Markdown: los capitulos, con sus tablas."""
    chapters = sorted(REPORT.glob("[0-9][0-9]-*.md"))
    parts = [expand(chapter.read_text(encoding="utf-8")) for chapter in chapters]
    return link_to_repository("\n\n".join(parts))


def fingerprint(text):
    """Una huella de lo que entra al PDF: el texto, la plantilla y las figuras.

    Va escrita dentro del PDF y report_test la busca ahi: el PDF versionado no puede
    quedar atras de sus fuentes sin que una prueba lo diga.
    """
    digest = hashlib.sha256(text.encode("utf-8"))
    digest.update((REPORT / "template.typ").read_text(encoding="utf-8").encode("utf-8"))
    for figure in sorted({path for _, path in re.findall(FIGURE, text)}):
        digest.update((REPORT / figure).read_bytes())
    return digest.hexdigest()[:16]


def main():
    global MACHINE
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--tabla", choices=TABLES, help="escribe solo esa tabla")
    parser.add_argument("--maquina", default=MACHINE, help="la carpeta de results/ con los datos")
    options = parser.parse_args()
    MACHINE = options.maquina
    if options.tabla:
        print(TABLES[options.tabla]())
        return
    text = source()
    left = re.findall(r"\{\{.*?\}\}", text)
    if left:
        sys.exit(f"quedan marcas sin reemplazar: {left}")

    markdown = REPORT / "report.md"
    typst_file = REPORT / "report.typ"
    markdown.write_text(pair_figures(text), encoding="utf-8")
    subprocess.run(
        [pandoc(), str(markdown), "--from", "markdown-citations-tex_math_dollars"]
        + ["--to", "typst", "--standalone", "--template", str(REPORT / "template.typ")]
        + ["--variable", f"fuentes={fingerprint(text)}"]
        + ["--columns", "200", "--output", str(typst_file)],
        check=True,
    )
    typst_text = typst_file.read_text(encoding="utf-8")
    # pandoc centra las celdas sin alineacion, y no protege un "+" al principio
    # de una celda, que en Typst empieza una lista.
    typst_text = typst_text.replace("align(center)[#table(", "align(left)[#table(")
    typst_text = re.sub(r"\[([+-]) ", r"[\\\1 ", typst_text)
    typst_file.write_text(typst_text, encoding="utf-8")

    import typst

    pdf = REPORT / "report.pdf"
    typst.compile(str(typst_file), output=str(pdf), root=str(ROOT))
    print(f"{pdf.relative_to(ROOT)}: {pdf.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
