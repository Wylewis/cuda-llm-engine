#!/bin/sh
# Prueba el ejecutable generate de punta a punta con el modelo entrenado: del
# texto del prompt al texto generado, pasando por el tokenizador y el motor.
#   tests/generate_cli_test.sh RUTA_AL_EJECUTABLE CARPETA_DEL_MODELO
set -e

generate=$1
model=$2
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

fail() {
  echo "FAIL  generate_cli_test: $1"
  exit 1
}

# Este prompt es uno de los de reference.json: su texto se codifica en los
# mismos 8 tokens, asi que la continuacion tiene que ser la que dio PyTorch.
# Si se cambia el modelo, este texto cambia con el.
"$generate" "$model" "whole family.
" 12 > "$work/out.txt" 2> "$work/stats.txt"
expected='whole family.
One day, a little girl named Lily came to the family. She saw the f'
[ "$(cat "$work/out.txt")" = "$expected" ] || fail "la continuacion no es la de la referencia"
grep -q "^prompt     8 tokens" "$work/stats.txt" || fail "no informa los tokens del prompt"
grep -q "^generados  12 tokens" "$work/stats.txt" || fail "no informa los tokens generados"
grep -q "^fin        limite de tokens" "$work/stats.txt" || fail "no dice por que se detuvo"

# El motor de GPU continua igual. Son 2 tokens porque la emulacion es lenta.
[ "$("$generate" --gpu "$model" "whole family.
" 2 2> /dev/null)" = "$("$generate" "$model" "whole family.
" 2 2> /dev/null)" ] || fail "con --gpu la continuacion no es la misma"

# Con azar, la misma semilla da el mismo texto y otra, otro.
random() {
  "$generate" --temperature 1 --top-k 50 --top-p 0.95 --seed "$1" "$model" "Once upon a time" 40 2> /dev/null
}
[ "$(random 1)" = "$(random 1)" ] || fail "la misma semilla no da el mismo texto"
[ "$(random 1)" != "$(random 2)" ] || fail "otra semilla da el mismo texto"
if "$generate" --temperature -1 "$model" "hola" 2> "$work/error.txt"; then
  fail "una temperatura negativa no dio error"
fi
grep -q "temperatura" "$work/error.txt" || fail "el error de la temperatura no se explica"

# Sin tokens que generar devuelve el prompt.
[ "$("$generate" "$model" "Once upon a time" 0 2> /dev/null)" = "Once upon a time" ] ||
  fail "con 0 tokens no devuelve el prompt"

# Con el prompt vacio escribe un texto nuevo y lo cierra por su cuenta.
"$generate" "$model" "" 250 > "$work/story.txt" 2> "$work/stats.txt"
[ "$(wc -c < "$work/story.txt")" -gt 100 ] || fail "con el prompt vacio no escribe nada"
grep -q "^fin        fin de texto" "$work/stats.txt" || fail "el texto nuevo no termina en un fin de texto"

# Un error se explica y sale con un codigo distinto de cero.
if "$generate" "$work/no_existe" "hola" 2> "$work/error.txt"; then
  fail "un modelo inexistente no dio error"
fi
grep -q "^generate: " "$work/error.txt" || fail "el error no se explica"
if "$generate" "$model" "hola" muchos 2> /dev/null; then
  fail "una cantidad de tokens invalida no dio error"
fi
if "$generate" "$model" > /dev/null 2>&1; then
  fail "sin prompt no dio error"
fi

# Un prompt mas largo que el contexto no entra.
long=$(awk 'BEGIN { for (i = 0; i < 300; ++i) printf "zq" }')
if "$generate" "$model" "$long" 1 2> "$work/error.txt"; then
  fail "un prompt mas largo que el contexto no dio error"
fi
grep -q "contexto" "$work/error.txt" || fail "no dice que el prompt no entra en el contexto"

echo "PASS  generate_cli_test"
