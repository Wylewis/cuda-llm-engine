#!/bin/sh
# Las lineas de tiempo del motor y de PyTorch con Nsight Systems.
#   ./bench/timeline.sh CARPETA_BUILD MODELO MODELO.pt SALIDA
# MODELO es la carpeta con weights.bin. En SALIDA quedan, por cada lado, los tiempos
# sin perfilar y perfilando, la captura (.nsys-rep, que se abre con Nsight Systems; y
# .sqlite, con lo mismo) y el resumen que imprime nsys. Despues, con las capturas de
# todos los modelos, bench/nsys_summary.py arma las tablas.
set -e
cd "$(dirname "$0")/.."

build=${1:?uso: $0 CARPETA_BUILD MODELO MODELO.pt SALIDA}
model=${2:?falta la carpeta del modelo}
torch_model=${3:?falta el modelo para PyTorch}
out=${4:?falta la carpeta de salida}
mkdir -p "$out"

# En WSL2 nsys descarta los kernels y las copias: no puede pasar sus marcas de tiempo
# al reloj de la CPU. Con este ajuste, que NVIDIA documenta para WSL2, las convierte
# CUPTI, con menos precision.
if grep -qi microsoft /proc/version; then
  config=$(nsys -z)
  mkdir -p "$(dirname "$config")"
  grep -qs '^CuptiUseRawGpuTimestamps=false' "$config" ||
    echo 'CuptiUseRawGpuTimestamps=false' >> "$config"
fi

profile() {
  name=$1
  shift
  "$@" --csv "$out/$name.csv"
  # Con 5 corridas hay mas de 300 pasos de decode, y la captura pesa menos.
  nsys profile --stats=true --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --force-overwrite=true --output "$out/$name" \
    "$@" --runs 5 --csv "$out/${name}_profiled.csv" > "$out/$name.log" 2>&1
}

profile engine "$build/timeline_bench" --model "$model"
profile torch python3 -W ignore bench/torch_timeline.py --model "$torch_model"
