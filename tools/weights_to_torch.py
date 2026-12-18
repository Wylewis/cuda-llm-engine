#!/usr/bin/env python3
"""Los pesos de un modelo, de weights.bin, en el formato que lee PyTorch.

  python3 tools/weights_to_torch.py models/tinystories export/tinystories/model.pt

third_party/reference/export.py escribe los dos archivos a la vez, pero necesita el
checkpoint del entrenamiento, que no esta en el repositorio. Con esto alcanza
weights.bin para medir a PyTorch con el modelo entrenado, sin volver a entrenar.
Necesita PyTorch.
"""

import argparse
import os
import struct
import sys

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "third_party", "reference"))

MAGIC = b"TLLM"
VERSION = 1
FIELDS = ("vocab_size", "d_model", "n_layers", "n_heads", "context", "conv_width", "window")


def read_model(path):
    """El modelo de `path`, que es un weights.bin, con sus pesos cargados."""
    import torch

    from model import Config, TinyLLM, ordered_tensors

    with open(path, "rb") as file:
        data = file.read()
    header = len(MAGIC) + 4 + 4 * len(FIELDS)
    if data[: len(MAGIC)] != MAGIC or len(data) < header:
        raise ValueError(f"{path} no es un archivo de pesos")
    (version,) = struct.unpack_from("<I", data, len(MAGIC))
    if version != VERSION:
        raise ValueError(f"{path} es de la version {version} y se esperaba la {VERSION}")
    values = struct.unpack_from(f"<{len(FIELDS)}i", data, len(MAGIC) + 4)
    config = Config(**dict(zip(FIELDS, values)))
    model = TinyLLM(config)
    at = header
    with torch.no_grad():
        # El mismo orden en que export.py los escribe.
        for tensor in ordered_tensors(model):
            size = 4 * tensor.numel()
            if at + size > len(data):
                raise ValueError(f"a {path} le faltan pesos")
            values = torch.frombuffer(bytearray(data[at : at + size]), dtype=torch.float32)
            tensor.copy_(values.reshape(tensor.shape))
            at += size
    if at != len(data):
        raise ValueError(f"a {path} le sobran {len(data) - at} bytes")
    return model.eval()


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("model", help="carpeta con weights.bin")
    parser.add_argument("out", help="el model.pt que se escribe")
    options = parser.parse_args()
    model = read_model(os.path.join(options.model, "weights.bin"))
    os.makedirs(os.path.dirname(os.path.abspath(options.out)), exist_ok=True)
    torch.save({"config": model.cfg.to_dict(), "model": model.state_dict()}, options.out)
    print(f"{options.out}: {model.num_parameters() / 1e6:.2f} millones de parametros")


if __name__ == "__main__":
    main()
