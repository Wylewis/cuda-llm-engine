"""El lado de PyTorch de las lineas de tiempo: lo mismo que timeline_bench.cu.

    python3 bench/torch_timeline.py --model MODELO.pt --csv SALIDA.csv

Un prompt de 64 tokens y 64 mas, con una secuencia y con 16, eligiendo cada token
con top-p y leyendolo al final de cada paso, que es lo que necesita un servidor
para entregarlo. Abre rangos de NVTX con los nombres del motor, para verlos con
Nsight Systems. Lo corre bench/timeline.sh.

Compilado con torch.compile repite siempre el mismo paso, como bench_torch.py: si la
posicion cambia, tiene que volver a compilar.
"""

import argparse
import csv
import os
import statistics
import sys
import time
from pathlib import Path

import torch
from torch.cuda import nvtx

# Importar los scripts no debe dejar __pycache__ dentro del repo.
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "bench"), str(ROOT / "third_party" / "reference")]

from bench_torch import load, sample_top_p  # noqa: E402
from torch_kernels import FIELDS, cool, cpu_model, nvidia_smi  # noqa: E402

PROMPT, GENERATED = 64, 64


def generator(model, clients, compiled):
    """Una funcion que genera GENERATED tokens en `clients` secuencias."""
    prompts = torch.randint(0, model.cfg.vocab_size, (clients, PROMPT), device="cuda")
    cache = model.new_cache(clients, "cuda")

    def step(token):
        return sample_top_p(model.decode_step(token, cache)[:, -1])

    fast_step = torch.compile(step, mode="reduce-overhead") if compiled else None

    def generate():
        with nvtx.range("prefill"):
            logits = model.prefill(prompts, cache)
            with nvtx.range("sample"):
                token = sample_top_p(logits[:, -1])
            token.tolist()
        for _ in range(GENERATED - 1):
            with nvtx.range("decode"):
                if compiled:
                    cache["pos"] = PROMPT
                    token = fast_step(token)
                else:
                    logits = model.decode_step(token, cache)
                    with nvtx.range("sample"):
                        token = sample_top_p(logits[:, -1])
                token.tolist()

    return generate


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--csv", required=True)
    options = parser.parse_args()

    environment = ["GPU (PyTorch)", torch.cuda.get_device_name(), torch.version.cuda]
    environment += [nvidia_smi("driver_version"), cpu_model(), os.cpu_count()]
    environment += [f"torch {torch.__version__}"]
    model = load(options.model, "cuda")
    shape = f"d_model={model.cfg.d_model} layers={model.cfg.n_layers}"
    rows = []
    with torch.no_grad():
        for variant in ("eager", "compiled"):
            for clients in (1, 16):
                generate = generator(model, clients, variant == "compiled")
                cool()
                start = time.perf_counter()
                while time.perf_counter() - start < 0.5:
                    generate()
                times = []
                for _ in range(options.runs):
                    # bench/nsys_summary.py busca estos rangos por su nombre.
                    with nvtx.range(f"{variant} clients={clients}"):
                        start = time.perf_counter()
                        generate()
                        times.append(1e6 * (time.perf_counter() - start))
                params = f"{shape} clients={clients} prompt={PROMPT} generated={GENERATED}"
                quartiles = statistics.quantiles(times, n=4, method="inclusive")
                print(f"{variant:<9} {params} mediana {quartiles[1] / 1e3:8.2f} ms", flush=True)
                values = [min(times), *quartiles, max(times)]
                rows.append(["timeline", variant, params, len(times), 1])
                rows[-1] += [f"{value:.4f}" for value in values] + environment + [variant]
    with open(options.csv, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(rows)


if __name__ == "__main__":
    main()
