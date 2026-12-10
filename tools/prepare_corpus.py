#!/usr/bin/env python3
"""Descarga el corpus y lo deja listo para el tokenizador.

  python3 tools/prepare_corpus.py        # escribe data/corpus.txt

El corpus es el archivo de validacion de TinyStories V2: cuentos cortos en
ingles escritos con GPT-4, publicados con licencia CDLA-Sharing-1.0. Se baja de
una revision fija del repositorio y se comprueba su SHA-256, para que el corpus
sea siempre el mismo.

En el archivo original los cuentos van separados por una linea `<|endoftext|>`.
El vocabulario del modelo son 256 bytes y 768 merges, sin lugar para un token
especial, asi que aqui cada cuento termina con el byte 0: el tokenizador lo
trata como fin de texto y nunca lo fusiona con sus vecinos.
"""

import argparse
import hashlib
import os
import sys
import urllib.request

REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
SOURCE_NAME = "TinyStoriesV2-GPT4-valid.txt"
SOURCE_URL = (
    f"https://huggingface.co/datasets/roneneldan/TinyStories/resolve/{REVISION}/{SOURCE_NAME}"
)
SOURCE_SHA256 = "6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d"
CORPUS_SHA256 = "ac3a314963fa0c1f5292b2ca7e442926d1ebd35eb66ca2e5902e705d558cbffc"

SEPARATOR = b"<|endoftext|>"
END_OF_TEXT = b"\x00"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_source(path):
    """El archivo original: el de `path` si ya esta y es el correcto; si no, se descarga."""
    if os.path.exists(path):
        with open(path, "rb") as file:
            data = file.read()
        if sha256(data) == SOURCE_SHA256:
            return data
        print(f"{path} no es el archivo esperado: se descarga de nuevo")
    print(f"descargando {SOURCE_URL}")
    with urllib.request.urlopen(SOURCE_URL) as response:
        data = response.read()
    if sha256(data) != SOURCE_SHA256:
        sys.exit(f"la descarga no coincide con el SHA-256 esperado ({SOURCE_SHA256})")
    with open(path, "wb") as file:
        file.write(data)
    return data


def build_corpus(source):
    """Los cuentos de `source`, cada uno terminado con el byte de fin de texto."""
    if END_OF_TEXT in source:
        sys.exit("el archivo original ya contiene el byte 0: no sirve como fin de texto")
    stories = [story.strip() for story in source.split(SEPARATOR)]
    stories = [story.replace(b"\r\n", b"\n") for story in stories if story]
    return b"".join(story + END_OF_TEXT for story in stories), len(stories)


def main():
    parser = argparse.ArgumentParser(description="Descarga y prepara el corpus.")
    parser.add_argument("--out", default="data/corpus.txt", help="archivo del corpus a escribir")
    args = parser.parse_args()

    directory = os.path.dirname(args.out) or "."
    os.makedirs(directory, exist_ok=True)
    source = read_source(os.path.join(directory, SOURCE_NAME))
    corpus, stories = build_corpus(source)
    if sha256(corpus) != CORPUS_SHA256:
        sys.exit(f"el corpus no coincide con el SHA-256 esperado ({CORPUS_SHA256})")
    with open(args.out, "wb") as file:
        file.write(corpus)
    print(f"{args.out}: {stories} cuentos, {len(corpus)} bytes, sha256 {sha256(corpus)}")


if __name__ == "__main__":
    main()
