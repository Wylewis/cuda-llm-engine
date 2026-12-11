#!/usr/bin/env python3
"""Muestra como texto las salidas de referencia de un modelo exportado.

  python3 tools/show_reference.py models/tinystories/reference.json models/tinystories/merges.txt

reference.json guarda, por cada prompt de referencia, sus tokens y los que el
modelo genera a continuacion eligiendo siempre el mas probable. Aqui se
decodifican con los merges del tokenizador para poder leerlos.
"""

import argparse
import json
import sys

BYTE_TOKENS = 256
MERGES_HEADER = "bpe 1"


def read_merges(path):
    """Los merges de `path`, en el formato que escribe `bpe train`."""
    with open(path, encoding="ascii") as file:
        lines = file.read().split("\n")
    if lines[0] != MERGES_HEADER:
        raise ValueError(f"{path} no empieza con '{MERGES_HEADER}'")
    count = int(lines[1])
    merges = [tuple(int(field) for field in line.split()) for line in lines[2 : 2 + count]]
    if len(merges) != count or any(len(merge) != 2 for merge in merges):
        raise ValueError(f"{path} no tiene los {count} merges que anuncia")
    return merges


def vocabulary(merges):
    """Los bytes de cada token: los 256 bytes y, despues, un token por merge."""
    vocab = [bytes([value]) for value in range(BYTE_TOKENS)]
    for left, right in merges:
        if not (0 <= left < len(vocab) and 0 <= right < len(vocab)):
            raise ValueError(f"el merge ({left}, {right}) usa un token que todavia no existe")
        vocab.append(vocab[left] + vocab[right])
    return vocab


def decode(tokens, vocab):
    return b"".join(vocab[token] for token in tokens)


def quoted(data):
    """`data` como texto entre comillas, con los saltos de linea escapados. Un
    corte a mitad de un caracter de varios bytes sale como el simbolo de reemplazo."""
    return json.dumps(data.decode("utf-8", errors="replace"), ensure_ascii=False)


def describe(reference, vocab):
    """Las lineas que describen cada prompt de `reference` y lo que le sigue."""
    lines = []
    for entry in reference["entries"]:
        prompt, greedy = entry["prompt"], entry["greedy"]
        lines.append(f"prompt de {len(prompt)} tokens, {len(greedy)} generados")
        lines.append(f"  prompt: {quoted(decode(prompt, vocab))}")
        lines.append(f"  sigue:  {quoted(decode(greedy, vocab))}")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Muestra como texto las salidas de referencia de un modelo exportado."
    )
    parser.add_argument("reference", help="reference.json escrito por export.py")
    parser.add_argument("merges", help="merges del tokenizador con que se entreno el modelo")
    args = parser.parse_args(argv)

    try:
        vocab = vocabulary(read_merges(args.merges))
        with open(args.reference, encoding="utf-8") as file:
            reference = json.load(file)
        lines = describe(reference, vocab)
    except (OSError, ValueError, KeyError, IndexError) as error:
        sys.exit(f"show_reference: {error}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
