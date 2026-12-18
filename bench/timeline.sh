#!/bin/sh
# Las lineas de tiempo del motor y de PyTorch con Nsight Systems.
#   ./bench/timeline.sh CARPETA_BUILD MODELO MODELO.pt SALIDA
# MODELO es la carpeta con weights.bin. En SALIDA quedan las capturas `engine` y
# `torch` de bench/nsys_profile.sh. Despues, con las de todos los modelos,
# bench/nsys_summary.py arma las tablas.
set -e
cd "$(dirname "$0")/.."

build=${1:?uso: $0 CARPETA_BUILD MODELO MODELO.pt SALIDA}
model=${2:?falta la carpeta del modelo}
torch_model=${3:?falta el modelo para PyTorch}
out=${4:?falta la carpeta de salida}

./bench/nsys_profile.sh "$out/engine" "$build/timeline_bench" --model "$model"
./bench/nsys_profile.sh "$out/torch" \
  python3 -W ignore bench/torch_timeline.py --model "$torch_model"
