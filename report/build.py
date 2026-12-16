"""Arma report/report.pdf: los capitulos de esta carpeta, las tablas que salen de
los CSV de results/ y la bitacora completa.

    pip install typst
    python3 report/build.py

Necesita pandoc en el PATH. En los capitulos, una linea {{tabla NOMBRE}} se
reemplaza por la tabla de ese nombre, que arma una funcion de aqui: ningun
numero de una tabla se copia a mano.
"""

import csv
import math
import re
import subprocess
import sys
from pathlib import Path

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parent
MACHINE = "rtx3060ti"
REPOSITORY = "https://github.com/Wylewis/cuda-llm-engine/blob/main/"


def load(name):
    """{(variante, {parametros}): mediana en microsegundos} de un CSV."""
    rows = {}
    path = ROOT / "results" / MACHINE / f"{name}.csv"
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
        min(median(train, "train_cpu_mt", merges=768, threads=n) for n in (1, 2, 4, 8, 16)),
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
    cpu, gpu = load("scale_first"), load("scale")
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
    for threads in (1, 4, 16):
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
    for count in (2, 4, 8, 16):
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
    "prefill": table_prefill,
    "decode": table_decode,
    "lineal": table_linear,
    "atencion": table_attention,
    "lote": table_batch,
    "grande": table_large,
    "servidor": table_server,
    "lote_continuo": table_continuous,
    "contadores": table_counters,
    "bpe": table_training,
    "sampling": table_sampling,
}


def expand(text):
    return re.sub(r"^\{\{tabla (\w+)\}\}$", lambda m: TABLES[m[1]](), text, flags=re.M)


def log_chapter():
    """La bitacora, sin su titulo: sus entradas quedan como secciones."""
    text = (ROOT / "docs" / "bitacora.md").read_text(encoding="utf-8")
    # Los SHA-256 enteros no entran en una columna; completos estan en el original.
    text = re.sub(r"\b([0-9a-f]{12})[0-9a-f]{52}\b", r"\1…", text)
    return "# Registro completo de experimentos\n" + text.split("\n", 1)[1]


def link_to_repository(text):
    """Los enlaces a archivos, no las figuras, apuntan al repositorio."""
    return re.sub(r"(?<!!)(\[[^\]]*\]\()\.\./", lambda m: m[1] + REPOSITORY, text)


def main():
    parts = []
    for chapter in sorted(REPORT.glob("[0-9][0-9]-*.md")):
        parts.append(expand(chapter.read_text(encoding="utf-8")))
        if chapter.name.startswith("09-"):
            parts.append(log_chapter())
    source = link_to_repository("\n\n".join(parts))
    left = re.findall(r"\{\{.*?\}\}", source)
    if left:
        sys.exit(f"quedan marcas sin reemplazar: {left}")

    markdown = REPORT / "report.md"
    typst_file = REPORT / "report.typ"
    markdown.write_text(source, encoding="utf-8")
    subprocess.run(
        ["pandoc", str(markdown), "--from", "markdown-citations-tex_math_dollars"]
        + ["--to", "typst", "--standalone", "--template", str(REPORT / "template.typ")]
        + ["--columns", "200", "--output", str(typst_file)],
        check=True,
    )
    text = typst_file.read_text(encoding="utf-8")
    # pandoc centra las celdas sin alineacion, y no protege un "+" al principio
    # de una celda, que en Typst empieza una lista.
    text = text.replace("align(center)[#table(", "align(left)[#table(")
    text = re.sub(r"\[([+-]) ", r"[\\\1 ", text)
    typst_file.write_text(text, encoding="utf-8")

    import typst

    pdf = REPORT / "report.pdf"
    typst.compile(str(typst_file), output=str(pdf), root=str(ROOT))
    print(f"{pdf.relative_to(ROOT)}: {pdf.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
