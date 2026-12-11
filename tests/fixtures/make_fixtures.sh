#!/bin/sh
# Genera los modelos de prueba de esta carpeta con el codigo de referencia.
#   ./tests/fixtures/make_fixtures.sh
# Son modelos minimos con pesos al azar, exportados por PyTorch junto con sus
# salidas de referencia. Cubren lo que el modelo entrenado no ejercita: la
# ventana deslizante y otros tamanos de cabeza, de filtro y de contexto.
# Necesita PyTorch. Los archivos que escribe estan en el repositorio, asi que
# solo hace falta correrlo para agregar o cambiar un modelo.
set -e
cd "$(dirname "$0")/../.."

fixture() {
  name=$1
  shift
  python3 third_party/reference/export.py --random --out "export/fixtures/$name" "$@"
  mkdir -p "tests/fixtures/$name"
  cp "export/fixtures/$name/weights.bin" "export/fixtures/$name/reference.json" \
    "tests/fixtures/$name/"
}

# Ventana de 6 sobre un contexto de 24: los prompts largos la recortan.
fixture window --vocab-size 64 --d-model 32 --layers 2 --heads 4 --context 24 \
  --conv-width 4 --window 6 --seed 1 --prompt-lengths 1,5,12,max
# Tres cabezas de 8, filtro de dos posiciones, tres capas y sin ventana.
fixture narrow --vocab-size 50 --d-model 24 --layers 3 --heads 3 --context 16 \
  --conv-width 2 --window 0 --seed 2 --prompt-lengths 1,2,9,max
# Filtro de seis posiciones, mas largo que algunos prompts, y ventana de 10.
fixture wide_conv --vocab-size 40 --d-model 16 --layers 1 --heads 2 --context 20 \
  --conv-width 6 --window 10 --seed 3 --prompt-lengths 1,3,8,max
