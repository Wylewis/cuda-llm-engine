#!/bin/sh
# Prueba el ejecutable bpe de punta a punta: aprende merges de un texto, lo
# codifica, lo decodifica y comprueba que vuelve identico.
#   tests/bpe_cli_test.sh RUTA_AL_EJECUTABLE
set -e

bpe=$1
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

i=0
while [ "$i" -lt 40 ]; do
  printf 'the cat sat on the mat and the dog ran to the cat. %s\n\000' "$i" >> "$work/text.txt"
  i=$((i + 1))
done

"$bpe" train "$work/text.txt" 20 "$work/merges.txt" > /dev/null
[ "$(sed -n 1p "$work/merges.txt")" = "bpe 1" ]
[ "$(sed -n 2p "$work/merges.txt")" = "20" ]

"$bpe" encode "$work/merges.txt" "$work/text.txt" "$work/tokens.bin" > /dev/null
"$bpe" decode "$work/merges.txt" "$work/tokens.bin" "$work/back.txt" > /dev/null
cmp "$work/text.txt" "$work/back.txt"

# En la GPU, o en su emulacion, sale lo mismo.
"$bpe" --gpu train "$work/text.txt" 20 "$work/merges_gpu.txt" > /dev/null
cmp "$work/merges.txt" "$work/merges_gpu.txt"
"$bpe" --gpu encode "$work/merges.txt" "$work/text.txt" "$work/tokens_gpu.bin" > /dev/null
cmp "$work/tokens.bin" "$work/tokens_gpu.bin"

# Dos bytes por token, y menos tokens que bytes tenia el texto.
text_bytes=$(wc -c < "$work/text.txt")
token_bytes=$(wc -c < "$work/tokens.bin")
[ $((token_bytes % 2)) -eq 0 ]
[ $((token_bytes / 2)) -lt "$text_bytes" ]

# Un error se explica y sale con un codigo distinto de cero.
if "$bpe" encode "$work/no_existe.txt" "$work/text.txt" "$work/x.bin" 2> /dev/null; then
  echo "FAIL  bpe_cli_test: un archivo de merges inexistente no dio error"
  exit 1
fi
if "$bpe" otra cosa mas aqui > /dev/null; then
  echo "FAIL  bpe_cli_test: un comando desconocido no dio error"
  exit 1
fi

echo "PASS  bpe_cli_test"
