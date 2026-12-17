"""Las operaciones sueltas de PyTorch en la GPU, para explicar los escenarios.

    python3 bench/torch_kernels.py --csv results/<maquina>/torch_kernels.csv

Mide lo que el motor hace con kernels propios: la capa lineal con una y con muchas
filas, el LayerNorm, la GELU y la atencion. Como el arnes, deja enfriar la tarjeta,
la hace trabajar medio segundo y repite cada operacion hasta 20 ms por corrida. El
CSV tiene las columnas del arnes.
"""

import argparse
import csv
import os
import statistics
import subprocess
import time

import torch
import torch.nn.functional as F

FIELDS = (
    "benchmark,variant,params,runs,iterations,min_us,q1_us,median_us,q3_us,max_us,"
    "backend,device,cuda,driver,cpu,threads,compiler,build"
).split(",")


def nvidia_smi(field):
    command = ["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()


def cool():
    for _ in range(60):
        if int(nvidia_smi("temperature.gpu")) <= 65:
            return
        time.sleep(2)


def measure(operation, runs, warmup):
    """Microsegundos por operacion en cada corrida, y cuantas tuvo cada una."""

    def batch(count):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(count):
            operation()
        torch.cuda.synchronize()
        return 1e6 * (time.perf_counter() - start)

    cool()
    start = time.perf_counter()
    while time.perf_counter() - start < 0.5:
        batch(4)
    count = 1
    while batch(count) < 20000:
        count *= 2
    return [batch(count) / count for _ in range(warmup + runs)][warmup:], count


def cpu_model():
    with open("/proc/cpuinfo", encoding="utf-8") as cpuinfo:
        names = [line.split(":", 1)[1].strip() for line in cpuinfo if line.startswith("model name")]
    return names[0] if names else "desconocido"


def cases():
    def random(*shape):
        return torch.randn(*shape, device="cuda")

    for name, width, out in (("fc1", 256, 1024), ("fc2", 1024, 256), ("big", 1024, 4096)):
        weight, bias = random(out, width), random(out)
        for rows in (1, 16, 256, 2048) if name == "big" else (1, 16, 256):
            x = random(rows, width)
            yield "linear", f"shape={name} rows={rows}", lambda x=x, w=weight, b=bias: F.linear(x, w, b)
    for rows in (1, 256):
        x, weight, bias = random(rows, 256), random(256), random(256)
        yield "layer_norm", f"rows={rows}", lambda x=x, w=weight, b=bias: F.layer_norm(x, (256,), w, b, 1e-5)
        wide = random(rows, 1024)
        yield "gelu", f"rows={rows}", lambda x=wide: F.gelu(x)
    one = random(1)
    yield "add_one_value", "rows=1", lambda: one + one
    for tokens in (1, 512, 2048):
        q, k, v = (random(1, 16, tokens, 64) for _ in range(3))
        yield "attention", f"tokens={tokens} window=0", lambda q=q, k=k, v=v: (
            F.scaled_dot_product_attention(q, k, v, is_causal=True)
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--csv")
    options = parser.parse_args()

    environment = ["GPU (PyTorch)", torch.cuda.get_device_name(), torch.version.cuda]
    environment += [nvidia_smi("driver_version"), cpu_model(), os.cpu_count()]
    environment += [f"torch {torch.__version__}", "eager"]
    rows = []
    with torch.no_grad():
        for variant, params, operation in cases():
            times, count = measure(operation, options.runs, options.warmup)
            quartiles = statistics.quantiles(times, n=4, method="inclusive")
            print(f"{variant:<14} {params:<24} mediana {quartiles[1]:10.2f} us", flush=True)
            values = [min(times), *quartiles, max(times)]
            rows.append(["torch_kernels", f"torch_{variant}", params, len(times), count])
            rows[-1] += [f"{value:.4f}" for value in values] + environment
    if options.csv:
        with open(options.csv, "w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(FIELDS)
            writer.writerows(rows)


if __name__ == "__main__":
    main()
