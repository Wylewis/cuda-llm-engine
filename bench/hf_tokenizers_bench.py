"""El tokenizador contra la biblioteca tokenizers de Hugging Face, que corre en la CPU.

    pip install tokenizers
    python3 bench/hf_tokenizers_bench.py --csv results/<maquina>/hf_tokenizers.csv

Aprende 256, 512 y 768 merges del corpus y lo codifica entero, de dos maneras:

- `own_merges`: como se usa normalmente. Corta el texto en palabras y trabaja una sola
  vez con cada palabra distinta. Sus merges no cruzan espacios, asi que no son los de
  este proyecto ni salen los mismos tokens.
- `same_merges`: con los merges de este proyecto y sin cortar en palabras. Los tokens
  tienen que ser los mismos, y se comprueba contra data/tokens.bin, que escribio el
  tokenizador propio.

Cada cantidad de hilos se mide en otro proceso, porque la biblioteca la lee una vez. El
CSV tiene las columnas del arnes.
"""

import argparse
import array
import csv
import os
import statistics
import subprocess
import sys
import tempfile
import time

FIELDS = (
    "benchmark,variant,params,runs,iterations,min_us,q1_us,median_us,q3_us,max_us,"
    "backend,device,cuda,driver,cpu,threads,compiler,build"
).split(",")


def byte_alphabet():
    """El caracter con que la biblioteca escribe cada byte: el mismo si se puede
    imprimir, y si no, uno a partir del 256."""
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    characters = {byte: chr(byte) for byte in printable}
    others = (byte for byte in range(256) if byte not in characters)
    characters.update((byte, chr(256 + index)) for index, byte in enumerate(others))
    return [characters[byte] for byte in range(256)]


def read_merges(path):
    with open(path, encoding="ascii") as file:
        lines = file.read().split("\n")[2:]
    return [tuple(map(int, line.split())) for line in lines if line]


def cpu_model():
    with open("/proc/cpuinfo", encoding="utf-8") as cpuinfo:
        names = [line.split(":", 1)[1].strip() for line in cpuinfo if line.startswith("model name")]
    return names[0] if names else "desconocido"


def measure(work, runs, warmup):
    """Los microsegundos de cada corrida y el ultimo resultado."""
    times, result = [], None
    for run in range(-warmup, runs):
        start = time.perf_counter()
        result = work()
        if run >= 0:
            times.append(1e6 * (time.perf_counter() - start))
    return times, result


def worker(options):
    import tokenizers
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    with open(options.corpus, "rb") as file:
        corpus = file.read()
    # El byte 0 separa los cuentos y ningun merge lo cruza. Cada uno se lleva el suyo.
    stories = [story + "\0" for story in corpus.decode("utf-8").split("\0")]
    stories[-1] = stories[-1][:-1]
    stories = [story for story in stories if story]
    rows = []

    def report(variant, params, times):
        quartiles = statistics.quantiles(times, n=4, method="inclusive")
        params += f" threads={options.threads}"
        print(f"{variant:<20} {params:<28} mediana {quartiles[1] / 1e6:8.3f} s", flush=True)
        rows.append(["hf_tokenizers", variant, params, len(times), 1])
        rows[-1] += [f"{value:.4f}" for value in (min(times), *quartiles, max(times))]
        rows[-1] += ["CPU", "-", "-", "-", cpu_model(), os.cpu_count()]
        rows[-1] += [f"tokenizers {tokenizers.__version__}", "Release"]

    def train(merges):
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        trainer = trainers.BpeTrainer(
            vocab_size=256 + merges,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        tokenizer.train_from_iterator(stories, trainer)
        return tokenizer

    own = None
    for merges in (256, 512, 768):
        times, own = measure(lambda: train(merges), options.runs, options.warmup)
        report("train_own_merges", f"merges={merges}", times)

    # Los merges de este proyecto con la notacion de la biblioteca.
    pieces = byte_alphabet()
    pairs = []
    for left, right in read_merges(options.merges):
        pairs.append((pieces[left], pieces[right]))
        pieces.append(pieces[left] + pieces[right])
    same = Tokenizer(models.BPE({piece: index for index, piece in enumerate(pieces)}, pairs))
    same.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    same.decoder = decoders.ByteLevel()

    for name, tokenizer in (("own_merges", own), ("same_merges", same)):
        times, encoded = measure(
            lambda tokenizer=tokenizer: tokenizer.encode_batch_fast(stories),
            options.runs,
            options.warmup,
        )
        tokens = array.array("H", (token for story in encoded for token in story.ids))
        report(f"encode_{name}", f"bytes={len(corpus)}", times)
        print(f"  {len(tokens)} tokens, {len(corpus) / len(tokens):.2f} bytes por token")
        if name == "same_merges":
            with open(options.tokens, "rb") as file:
                if tokens.tobytes() != file.read():
                    sys.exit("con los mismos merges no salen los tokens de este proyecto")
            print("  identicos a los del tokenizador propio")

    with open(options.csv, "a", encoding="utf-8", newline="") as file:
        csv.writer(file, lineterminator="\n").writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--corpus", default="data/corpus.txt")
    parser.add_argument("--merges", default="models/tinystories/merges.txt")
    parser.add_argument("--tokens", default="data/tokens.bin")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--csv")
    parser.add_argument("--threads", type=int, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.threads:
        worker(options)
        return
    with tempfile.TemporaryDirectory() as folder:
        out = options.csv or os.path.join(folder, "times.csv")
        with open(out, "w", encoding="utf-8", newline="") as file:
            csv.writer(file, lineterminator="\n").writerow(FIELDS)
        for threads in (1, os.cpu_count()):
            environment = dict(os.environ, RAYON_NUM_THREADS=str(threads))
            environment["TOKENIZERS_PARALLELISM"] = "true" if threads > 1 else "false"
            command = [sys.executable, __file__, "--threads", str(threads), "--csv", out]
            for name in ("corpus", "merges", "tokens", "runs", "warmup"):
                command += [f"--{name}", str(getattr(options, name))]
            subprocess.run(command, env=environment, check=True)


if __name__ == "__main__":
    main()
