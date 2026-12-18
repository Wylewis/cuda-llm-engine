#!/bin/sh
# La demo del servidor, en tres escenas: muchos clientes con la GPU, los mismos con
# un solo lugar en el lote, y con el motor de CPU. El guion esta en docs/demo.md.
#   ./tools/demo.sh             espera Enter entre una escena y la siguiente
#   DEMO_AUTO=1 ./tools/demo.sh no espera, para probarla
# Usa build-cuda, o la carpeta que diga BUILD. La primera vez la construye.
set -e
cd "$(dirname "$0")/.."

build=${BUILD:-build-cuda}
model=models/tinystories
if [ ! -x "$build/serve" ]; then
  echo "Construyendo en $build (solo la primera vez)..."
  cmake -S . -B "$build" -DUSE_CUDA=ON > /dev/null
  cmake --build "$build" -j "$(nproc)" --target serve > /dev/null
fi

scene() {
  printf '\n\033[1m%s\033[0m\n%s\n' "$1" "$2"
  [ -n "$DEMO_AUTO" ] || { printf '   [Enter para empezar] '; read -r _; }
  shift 2
  echo "\$ $*"
  "$@"
}

clear 2> /dev/null || true
printf '\033[1mTinyLLM: un servidor de inferencia en C++ y CUDA\033[0m\n'
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2> /dev/null || true

scene "1. 16 clientes a la vez, con 16 lugares en el lote" \
  "Un solo hilo es dueno de la GPU. En cada paso genera un token para todas las peticiones activas." \
  "$build/serve" --clients 16 --requests 40 --slots 16 --tokens 200 --show 2 --period 500 "$model"

scene "2. Los mismos 16 clientes, con un solo lugar" \
  "Sin lote, las peticiones se atienden de a una y las demas esperan en la cola." \
  "$build/serve" --clients 16 --requests 5 --slots 1 --tokens 200 --show 0 --period 500 "$model"

scene "3. Lo mismo que la primera, con el motor de CPU" \
  "El mismo servidor y el mismo modelo, sin la tarjeta." \
  "$build/serve" --cpu --clients 16 --requests 2 --slots 16 --tokens 200 --show 0 --period 500 "$model"

printf '\nEl motor da los mismos tokens que PyTorch con los mismos pesos, en la CPU y en la GPU.\n'
