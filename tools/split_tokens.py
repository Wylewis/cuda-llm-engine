#!/usr/bin/env python3
"""Separa los tokens del corpus en entrenamiento y validacion.

  python3 tools/split_tokens.py data/tokens.bin data/train.bin data/val.bin

Los tokens son uint16 little-endian sin cabecera: asi los escribe `bpe encode`
y asi los lee el entrenamiento de referencia. La validacion son los ultimos
cuentos del corpus, como mucho el 10 % de los tokens. El corte cae en un fin de
cuento, para que ninguno de los dos archivos empiece a mitad de uno.
"""

import argparse
import array
import hashlib
import sys

END_OF_TEXT = 0
TOKEN_BYTES = 2


def to_tokens(data):
    """Los tokens guardados en `data`."""
    if len(data) % TOKEN_BYTES != 0:
        raise ValueError(f"{len(data)} bytes no son una cantidad entera de tokens de 16 bits")
    tokens = array.array("H")
    tokens.frombytes(data)
    if sys.byteorder == "big":
        tokens.byteswap()
    return tokens


def split_point(tokens, val_fraction):
    """Cuantos tokens van a entrenamiento: el corte es el primer fin de cuento
    que deja para validacion como mucho `val_fraction` del total."""
    if not 0 < val_fraction < 1:
        raise ValueError("la fraccion de validacion tiene que estar entre 0 y 1")
    total = len(tokens)
    if total == 0:
        raise ValueError("el archivo no tiene tokens")
    least_train = total - int(total * val_fraction)
    rest = tokens[least_train - 1 :]
    cut = least_train + rest.index(END_OF_TEXT) if END_OF_TEXT in rest else total
    if cut == total:
        raise ValueError("no hay un fin de cuento que deje tokens para la validacion")
    return cut


def describe(path, data):
    stories = to_tokens(data).count(END_OF_TEXT)
    digest = hashlib.sha256(data).hexdigest()
    return f"{path}: {len(data) // TOKEN_BYTES} tokens, {stories} cuentos, sha256 {digest}"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Separa los tokens del corpus en entrenamiento y validacion."
    )
    parser.add_argument("tokens", help="tokens del corpus entero, como los escribe bpe encode")
    parser.add_argument("train", help="archivo de entrenamiento a escribir")
    parser.add_argument("val", help="archivo de validacion a escribir")
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.1,
        help="parte de los tokens que va a validacion, como mucho (por defecto 0.1)",
    )
    args = parser.parse_args(argv)

    try:
        with open(args.tokens, "rb") as file:
            data = file.read()
        cut = split_point(to_tokens(data), args.val_fraction) * TOKEN_BYTES
    except (OSError, ValueError) as error:
        sys.exit(f"split_tokens: {args.tokens}: {error}")

    for path, part in ((args.train, data[:cut]), (args.val, data[cut:])):
        with open(path, "wb") as file:
            file.write(part)
        print(describe(path, part))


if __name__ == "__main__":
    main()
