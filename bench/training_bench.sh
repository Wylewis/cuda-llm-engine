#!/bin/sh
# Entrena las variantes de la entrada 4 de la bitacora y resume sus resultados.
#   ./bench/training_bench.sh <maquina>          escribe results/<maquina>/training/
#   ./bench/training_bench.sh <maquina> quick    un modelo minimo, para probar el script
# Necesita data/train.bin y data/val.bin. Los checkpoints quedan en runs/, o en
# la carpeta que diga RUNS_DIR.
set -e
cd "$(dirname "$0")/.."
# Sin esto, por una tuberia el progreso de train.py no se ve hasta que termina.
export PYTHONUNBUFFERED=1

machine=${1:?uso: $0 <maquina> [quick]}
runs=${RUNS_DIR:-runs}
out=results/$machine/training
names="base_s1337 base_s1 base_s2 mid_s1337 long_s1337 amp_s1337"
mid_steps=6000
long_steps=12000
size=""
if [ "${2:-}" = quick ]; then
  out=$runs/quick_summary
  mid_steps=30
  long_steps=40
  size="--steps 20 --eval-every 10 --eval-batches 2 --batch 4 --warmup 5 --d-model 32 --layers 1 --heads 2 --context 32"
fi

train() {
  name=$1
  shift
  echo "== $name"
  # shellcheck disable=SC2086
  python3 third_party/reference/train.py --data data --out "$runs/$name" --vocab-size 1024 $size "$@"
}

train base_s1337
train base_s1 --seed 1
train base_s2 --seed 2
train mid_s1337 --steps "$mid_steps"
train long_s1337 --steps "$long_steps"
train amp_s1337 --amp

mkdir -p "$out"
dirs=""
for name in $names; do
  # train.py escribe el CSV con fin de linea de Windows.
  tr -d '\r' < "$runs/$name/losses.csv" > "$out/$name.csv"
  dirs="$dirs $runs/$name"
done
# shellcheck disable=SC2086
python3 bench/training_summary.py --train data/train.bin --val data/val.bin \
  --csv "$out/summary.csv" $dirs
