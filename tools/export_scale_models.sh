#!/bin/sh
# Genera los modelos grandes del enunciado, con pesos al azar, y sus salidas de
# referencia. Los escribe el codigo del curso, asi que el motor y PyTorch usan
# los mismos pesos. Necesita PyTorch.
#   ./tools/export_scale_models.sh              el de la tabla de escenarios y sus ventanas
#   ./tools/export_scale_models.sh 512x6 768x12 otros tamanos: d_model x capas
# Cada uno queda en export/scale_<d_model>x<capas>[_w<ventana>], que git ignora:
# el mas grande ocupa 618 MB, y otro tanto su copia para PyTorch.
# Despues, para comparar el motor con PyTorch:
#   ./build/reference_test export/scale_*
set -e
cd "$(dirname "$0")/.."

# Los prompts: de un token al contexto entero. Con 1998 se generan 50 tokens
# hasta llenarlo, que es donde se prueba el final del KV cache.
model() {
  size=$1
  window=$2
  d_model=${size%x*}
  layers=${size#*x}
  name=scale_$size
  [ "$window" -eq 0 ] || name=${name}_w$window
  python3 third_party/reference/export.py --random --vocab-size 1024 --context 2048 \
    --d-model "$d_model" --layers "$layers" --heads $((d_model / 64)) --window "$window" \
    --prompt-lengths 1,32,512,1998,max --out "export/$name"
}

if [ $# -gt 0 ]; then
  for size in "$@"; do
    model "$size" 0
  done
else
  model 1024x12 0
  model 1024x12 128
  model 1024x12 512
fi
