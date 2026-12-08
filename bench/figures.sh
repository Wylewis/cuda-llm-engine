#!/bin/sh
# Regenera las figuras de results/ a partir de sus CSV.
#   ./bench/figures.sh
# Cada benchmark agrega aqui las suyas: es el unico lugar que sabe que titulo
# y que serie de referencia lleva cada figura.
set -e
cd "$(dirname "$0")/.."

plot() {
  python3 bench/plot.py "$@"
}

for csv in results/*/launch_overhead.csv; do
  plot "$csv" \
    --title "Tiempo de out[i] = scale · x[i] + y[i] en CPU, en GPU y en GPU con sus copias" \
    --xlabel "n, elementos por arreglo"
  plot "$csv" --view speedup --baseline cpu_seq \
    --title "Cuántas veces más rápida que un hilo de CPU es la GPU, con y sin las copias" \
    --xlabel "n, elementos por arreglo"
done
