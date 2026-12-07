#!/bin/sh
# Construye el proyecto y corre todas las pruebas.
#   ./run_all_tests.sh         emulacion en CPU y, si hay nvcc, tambien con CUDA
#   ./run_all_tests.sh cpu     solo la emulacion en CPU
#   ./run_all_tests.sh cuda    solo con CUDA
set -e

mode=${1:-auto}
root=$(cd "$(dirname "$0")" && pwd)
jobs=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)

run_suite() {
  title=$1
  build_dir=$2
  shift 2
  echo "== $title =="
  cmake -S "$root" -B "$root/$build_dir" "$@" > /dev/null
  cmake --build "$root/$build_dir" -j "$jobs"
  (cd "$root/$build_dir" && ctest --output-on-failure)
}

case "$mode" in
  cpu | auto)
    run_suite "emulacion en CPU" build -DUSE_CUDA=OFF
    ;;
esac

case "$mode" in
  cuda)
    run_suite "CUDA" build-cuda -DUSE_CUDA=ON
    ;;
  auto)
    if command -v nvcc > /dev/null 2>&1; then
      run_suite "CUDA" build-cuda -DUSE_CUDA=ON
    else
      echo "== CUDA == nvcc no encontrado: se omite"
    fi
    ;;
  cpu) ;;
  *)
    echo "uso: $0 [cpu|cuda]" >&2
    exit 2
    ;;
esac
