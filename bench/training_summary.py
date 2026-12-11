#!/usr/bin/env python3
"""Resume entrenamientos hechos con third_party/reference/train.py.

  python3 bench/training_summary.py --train data/train.bin --val data/val.bin \\
      --csv results/rtx3060ti/training/summary.csv runs/base_s1337 runs/long_s1337

Escribe una fila por carpeta de entrenamiento: sus opciones, cuanto tardo y la
perdida de su ultimo checkpoint sobre los dos archivos de tokens enteros.
train.py solo anota la perdida de una muestra de 20 lotes, que ademas cambia
con la semilla; para comparar entrenamientos hay que medirlos sobre lo mismo.

La perdida es la entropia cruzada media, en nats por token, sobre ventanas de
un contexto que no se solapan. Cada fila lleva el entorno en que se midio.
Necesita PyTorch.
"""

import argparse
import csv
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REFERENCE = os.path.join(ROOT, "third_party", "reference")

COLUMNS = (
    "variant",
    "steps",
    "seed",
    "precision",
    "parameters",
    "train_seconds",
    "tokens_per_second",
    "logged_train_loss",
    "logged_val_loss",
    "train_loss",
    "val_loss",
    "device",
    "cuda",
    "driver",
    "torch",
    "cpu",
)


class SummaryError(Exception):
    """Un problema con una carpeta de entrenamiento, que se explica sin traza."""


def read_run(run_dir):
    """Lo que train.py dejo anotado en `run_dir`: opciones, tiempo y ultima perdida."""
    try:
        with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as file:
            config = json.load(file)
        with open(os.path.join(run_dir, "losses.csv"), newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
    except OSError as error:
        raise SummaryError(f"{run_dir}: {error}")
    options = config["train_args"]
    if not rows or int(rows[-1]["step"]) != options["steps"]:
        raise SummaryError(f"{run_dir}: el entrenamiento no llego a los {options['steps']} pasos")
    last = rows[-1]
    seconds = float(last["elapsed_s"])
    return {
        "variant": os.path.basename(os.path.normpath(run_dir)),
        "steps": options["steps"],
        "seed": options["seed"],
        "precision": "FP16" if options["amp"] and options["device"] == "cuda" else "FP32",
        "train_seconds": f"{seconds:.1f}",
        "tokens_per_second": f"{int(last['tokens_seen']) / seconds:.0f}",
        "logged_train_loss": last["train_loss"],
        "logged_val_loss": last["val_loss"],
    }


def window_count(tokens, context):
    """Cuantas ventanas de `context` tokens entran sin solaparse, cada una con
    el token que le sigue."""
    return max(0, (tokens - 1) // context)


def file_loss(model, tokens, device, batch=64):
    """Perdida media de `model` sobre todas las ventanas de `tokens`."""
    import torch
    import torch.nn.functional as F

    context = model.cfg.context
    count = window_count(tokens.numel(), context)
    if count == 0:
        raise SummaryError(f"hacen falta mas de {context} tokens para medir la perdida")
    inputs = tokens[: count * context].view(count, context)
    targets = tokens[1 : count * context + 1].view(count, context)
    total = 0.0
    with torch.no_grad():
        for start in range(0, count, batch):
            logits, _ = model(inputs[start : start + batch].to(device))
            expected = targets[start : start + batch].to(device)
            total += F.cross_entropy(
                logits.flatten(0, 1).float(), expected.flatten(), reduction="sum"
            ).item()
    return total / (count * context)


def cpu_name():
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as file:
            for line in file:
                if line.startswith("model name") and ":" in line:
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "-"


def driver_version():
    """La version del driver no esta en PyTorch; nvidia-smi la conoce."""
    command = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
    try:
        output = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return "-"
    return output.strip().splitlines()[0] if output.strip() else "-"


def environment(device):
    import torch

    on_gpu = device == "cuda"
    return {
        "device": torch.cuda.get_device_name(0) if on_gpu else "-",
        "cuda": torch.version.cuda if on_gpu else "-",
        "driver": driver_version() if on_gpu else "-",
        "torch": torch.__version__,
        "cpu": cpu_name(),
    }


def summarize(run_dir, files, device):
    """La fila de `run_dir`. `files` son los tokens de entrenamiento y de validacion."""
    import torch

    sys.path.insert(0, REFERENCE)
    from model import Config, TinyLLM
    from train import load_tokens

    row = read_run(run_dir)
    checkpoint = torch.load(
        os.path.join(run_dir, "ckpt.pt"), map_location="cpu", weights_only=True
    )
    if checkpoint["step"] != row["steps"]:
        raise SummaryError(f"{run_dir}: el checkpoint es del paso {checkpoint['step']}")
    model = TinyLLM(Config(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    row["parameters"] = model.num_parameters()
    for column, path in zip(("train_loss", "val_loss"), files):
        tokens = load_tokens(path, model.cfg.vocab_size)
        row[column] = f"{file_loss(model, tokens, device):.4f}"
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Resume entrenamientos de third_party/reference/train.py."
    )
    parser.add_argument("runs", nargs="+", help="carpetas escritas por train.py con --out")
    parser.add_argument("--train", required=True, help="tokens de entrenamiento")
    parser.add_argument("--val", required=True, help="tokens de validacion")
    parser.add_argument("--csv", required=True, help="resumen a escribir")
    parser.add_argument("--device", help="cuda o cpu; por defecto, cuda si hay una GPU")
    args = parser.parse_args(argv)

    try:
        import torch
    except ImportError:
        print("training_summary.py: falta PyTorch", file=sys.stderr)
        return 1
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    try:
        measured = environment(device)
        rows = []
        for run_dir in args.runs:
            rows.append({**summarize(run_dir, (args.train, args.val), device), **measured})
            last = rows[-1]
            print(
                f"{last['variant']}: {last['steps']} pasos en {last['train_seconds']} s, "
                f"entrenamiento {last['train_loss']}, validacion {last['val_loss']}"
            )
    except SummaryError as error:
        print(f"training_summary.py: {error}", file=sys.stderr)
        return 1

    directory = os.path.dirname(args.csv)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(args.csv, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{args.csv}: {len(rows)} entrenamientos")
    return 0


if __name__ == "__main__":
    sys.exit(main())
