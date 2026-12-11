#!/bin/sh
# Exporta un entrenamiento y lo deja en models/<nombre>/: los pesos, las
# salidas de referencia contra las que se prueba el motor y la configuracion
# con que se entreno.
#   ./tools/export_model.sh runs/long_s1337 tinystories
# Los prompts de referencia se cortan de data/val.bin. En export/<nombre>/
# queda ademas model.pt, los mismos pesos para PyTorch.
set -e
cd "$(dirname "$0")/.."

run=${1:?uso: $0 <carpeta del entrenamiento> <nombre del modelo>}
name=${2:?uso: $0 <carpeta del entrenamiento> <nombre del modelo>}

python3 third_party/reference/export.py --ckpt "$run/ckpt.pt" --prompts data/val.bin \
  --out "export/$name"
mkdir -p "models/$name"
cp "export/$name/weights.bin" "export/$name/reference.json" "models/$name/"
cp "$run/config.json" "models/$name/config.json"
echo "models/$name: weights.bin, reference.json y config.json"
