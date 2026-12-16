#!/bin/sh
# Prueba la demostracion del servidor con el modelo entrenado y el motor de CPU.
#   tests/serve_cli_test.sh RUTA_A_SERVE RUTA_A_GENERATE CARPETA_DEL_MODELO
set -e

serve=$1
generate=$2
model=$3
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

fail() {
  echo "FAIL  serve_cli_test: $1"
  exit 1
}

"$serve" --cpu --slots 3 --clients 4 --requests 2 --tokens 12 --temperature 0 --period 5 \
  "$model" > "$work/out.txt" 2> "$work/metrics.txt"
grep -q "^respuestas   8 de 8$" "$work/out.txt" || fail "no llegaron todas las respuestas"
[ "$(grep -c "^\[cliente" "$work/out.txt")" = 8 ] || fail "alguna respuesta se escribio mal"
grep -q "tokens/s" "$work/metrics.txt" || fail "no escribio las metricas"

# La misma continuacion que sin servidor.
prompt="The sun was hot and the dog was"
"$generate" "$model" "$prompt" 12 2> /dev/null > "$work/alone.txt"
grep -qF "$(head -1 "$work/alone.txt")" "$work/out.txt" ||
  fail "el servidor no contesta lo mismo que generate"

if "$serve" --cpu --slots 0 "$model" 2> "$work/error.txt"; then
  fail "acepta cero lugares"
fi
grep -q "cantidad valida" "$work/error.txt" || fail "no explica el error"
if "$serve" --cpu "$work/no-existe" 2> /dev/null; then
  fail "acepta un modelo que no existe"
fi
echo "PASS  serve_cli_test"
