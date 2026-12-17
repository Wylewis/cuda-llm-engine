#!/bin/sh
# Los tiempos de PyTorch en los siete escenarios, con bench_torch.py sin tocar.
#   ./bench/torch_scoreboard.sh ENTRENADO.pt GRANDE.pt CORPUS SALIDA.csv [cuda|cpu]
# Corre los escenarios de a uno y deja enfriar la tarjeta antes de cada uno, como
# hace el arnes con el motor: a 90 grados baja su reloj (entrada 22 de la
# bitacora). Necesita PyTorch y, para S6, pip install tokenizers.
set -e
cd "$(dirname "$0")/.."

trained=${1:?uso: $0 ENTRENADO.pt GRANDE.pt CORPUS SALIDA.csv [cuda|cpu]}
scale=${2:?falta el modelo grande}
corpus=${3:?falta el corpus}
out=${4:?falta el CSV de salida}
device=${5:-cuda}
part=$(mktemp)
trap 'rm -f "$part"' EXIT

cool() {
  [ "$device" = cuda ] || return 0
  waited=0
  while [ "$waited" -lt 120 ] &&
    [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits)" -gt 65 ]; do
    sleep 2
    waited=$((waited + 2))
  done
}

rm -f "$out"
for scenario in S1 S2 S3 S4 S5 S6 S7; do
  case $scenario in
    S1 | S5 | S7) set -- --trained "$trained" ;;
    S2 | S3 | S4) set -- --scale "$scale" ;;
    S6) set -- --corpus "$corpus" ;;
  esac
  if [ "$device" = cpu ]; then
    [ "$scenario" != S6 ] || continue  # no depende de la tarjeta: ya esta en el otro
    set -- "$@" --threads "$(nproc)" --runs 10 --warmup 1
  else
    set -- "$@" --runs 20
  fi
  cool
  python3 -W ignore third_party/reference/bench_torch.py \
    "$@" --only "$scenario" --device "$device" --csv "$part"
  if [ -e "$out" ]; then
    tail -n +2 "$part" >> "$out"
  else
    cp "$part" "$out"
  fi
done
