#!/bin/sh
# Corre un benchmark dos veces, sin perfilar y con Nsight Systems.
#   ./bench/nsys_profile.sh CAPTURA COMANDO [OPCIONES]
# Deja sus tiempos en CAPTURA.csv y CAPTURA_profiled.csv, la captura en
# CAPTURA.nsys-rep, que se abre con Nsight Systems, y en CAPTURA.sqlite, con lo mismo,
# y en CAPTURA.log el resumen que imprime nsys.
set -e

capture=${1:?uso: $0 CAPTURA COMANDO [OPCIONES]}
shift
mkdir -p "$(dirname "$capture")"

# En WSL2 nsys descarta los kernels y las copias: no puede pasar sus marcas de tiempo
# al reloj de la CPU. Con este ajuste, que NVIDIA documenta para WSL2, las convierte
# CUPTI, con menos precision.
if grep -qi microsoft /proc/version; then
  config=$(nsys -z)
  mkdir -p "$(dirname "$config")"
  grep -qs '^CuptiUseRawGpuTimestamps=false' "$config" ||
    echo 'CuptiUseRawGpuTimestamps=false' >> "$config"
fi

"$@" --csv "$capture.csv"
# Con 5 corridas alcanza para una mediana, y la captura pesa menos.
nsys profile --stats=true --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --force-overwrite=true --output "$capture" \
  "$@" --runs 5 --csv "${capture}_profiled.csv" > "$capture.log" 2>&1
