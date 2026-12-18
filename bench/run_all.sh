#!/bin/sh
# Todas las mediciones que usan las tablas del reporte, una tras otra.
#   ./bench/run_all.sh MAQUINA [CARPETA_BUILD]
# Deja un CSV por medicion en results/MAQUINA/. Despues:
#   python3 report/build.py --maquina MAQUINA --tabla NOMBRE
#
# Necesita la construccion con -DUSE_CUDA=ON (por defecto en build-cuda), y:
#   data/corpus.txt y data/tokens.bin     tools/prepare_corpus.py y bpe encode
#   export/tinystories/model.pt           tools/weights_to_torch.py
#   export/scale_1024x12                  tools/export_scale_models.sh 1024x12
#   PyTorch, pip install tokenizers y, para las lineas de tiempo y el roofline, nsys
#
# Una medicion cuyo CSV ya esta no se repite: si la sesion se corta, se vuelve a
# llamar y sigue donde quedo. Con RUNS=3 cada caso se mide 3 veces en lugar de las
# que usa el reporte, para una pasada de prueba; los que duran decenas de segundos
# ya usan pocas.
#
# Los CSV del repositorio que no salen de aqui (prefill.csv, gpu_decode.csv y otros
# sin _opt) son mediciones de versiones anteriores del codigo, que la bitacora
# conserva: los mismos programas escriben hoy los _opt.
set -e
cd "$(dirname "$0")/.."

machine=${1:?uso: $0 MAQUINA [CARPETA_BUILD]}
build=${2:-build-cuda}
out=results/$machine
trained=models/tinystories
trained_pt=export/tinystories/model.pt
scale=export/scale_1024x12
mkdir -p "$out"

for needed in "$build/scoreboard_bench" data/corpus.txt data/tokens.bin "$trained_pt" \
  "$scale/weights.bin" "$scale/model.pt"; do
  [ -e "$needed" ] || { echo "falta $needed: los pasos estan al principio de este script" >&2; exit 1; }
done

# run NOMBRE COMANDO...: corre el comando con --csv results/MAQUINA/NOMBRE.csv.
run() {
  name=$1
  shift
  if [ -s "$out/$name.csv" ]; then
    echo "== $name: ya esta"
    return 0
  fi
  echo "== $name $(date +%H:%M:%S)"
  "$@" --csv "$out/$name.part" > "$out/$name.log" 2>&1 || {
    tail -n 5 "$out/$name.log" >&2
    exit 1
  }
  mv "$out/$name.part" "$out/$name.csv"
}

# runs CORRIDAS CALENTAMIENTO: las del reporte, o las de RUNS si se dio.
runs() {
  if [ -n "$RUNS" ]; then
    echo "--runs $RUNS --warmup 1"
  else
    echo "--runs $1 --warmup $2"
  fi
}

fast=$(runs 20 3)
slow=$(runs 10 1)

# El tokenizador.
run bpe_train "$build/bpe_train_bench" $slow
run bpe_encode "$build/bpe_encode_bench" $slow
run bpe_threads "$build/bpe_threads_bench" $(runs 5 1)
run gpu_bpe "$build/gpu_bpe_bench" $slow
[ -s "$out/hf_tokenizers.csv" ] || {
  echo "== hf_tokenizers $(date +%H:%M:%S)"
  python3 bench/hf_tokenizers_bench.py --runs "${RUNS:-10}" --csv "$out/hf_tokenizers.csv" \
    > "$out/hf_tokenizers.log" 2>&1
}

# El motor de CPU.
run prefill_opt "$build/prefill_bench" $fast
run decode_opt "$build/decode_bench" $fast
run kernels_opt "$build/kernels_bench" $fast
run decode_layers_opt "$build/decode_layers_bench" $fast
run linear "$build/linear_bench" $fast
run pool "$build/pool_bench" $fast
run kernels_threads "$build/kernels_threads_bench" $fast
run engine_threads "$build/engine_threads_bench" $fast

# Los kernels de GPU, sueltos.
run launch_overhead "$build/launch_overhead_bench" $fast
run gpu_kernels "$build/gpu_kernels_bench" $fast
run gpu_linear "$build/gpu_linear_bench" $fast
run gpu_attention_opt "$build/gpu_attention_bench" $fast
run gpu_sampling "$build/gpu_sampling_bench" $fast
run gpu_crossover "$build/gpu_crossover_bench" $fast

# El motor de GPU y el servidor.
run gpu_prefill_opt "$build/gpu_prefill_bench" $fast
run gpu_decode_opt "$build/gpu_decode_bench" $fast
run gpu_batch "$build/gpu_batch_bench" $fast
run scale "$build/scale_bench" $slow --seq-runs 1
run server_overhead "$build/server_overhead_bench" $fast
run server "$build/server_bench" $slow --latencies "$out/server_latency.csv"

# Contra PyTorch.
run scoreboard "$build/scoreboard_bench" $fast --scale "$scale"
run scoreboard_cpu "$build/scoreboard_bench" $slow --scale "$scale" --side cpu
for device in cuda cpu; do
  name=torch_scoreboard
  [ "$device" = cuda ] || name=torch_cpu
  [ -s "$out/$name.csv" ] || {
    echo "== $name $(date +%H:%M:%S)"
    ./bench/torch_scoreboard.sh "$trained_pt" "$scale/model.pt" data/corpus.txt \
      "$out/$name.csv" "$device" > "$out/$name.log" 2>&1
  }
done
[ -s "$out/torch_kernels.csv" ] || {
  echo "== torch_kernels $(date +%H:%M:%S)"
  python3 bench/torch_kernels.py --csv "$out/torch_kernels.csv" > "$out/torch_kernels.log" 2>&1
}

# Las lineas de tiempo y el roofline, con Nsight Systems. Las capturas quedan en
# runs/nsys, fuera del repositorio.
if command -v nsys > /dev/null 2>&1; then
  captures=runs/nsys/$machine
  [ -s "$out/timeline.csv" ] || {
    echo "== timeline $(date +%H:%M:%S)"
    ./bench/timeline.sh "$build" "$trained" "$trained_pt" "$captures/trained" > "$out/timeline.log" 2>&1
    ./bench/timeline.sh "$build" "$scale" "$scale/model.pt" "$captures/scale" >> "$out/timeline.log" 2>&1
    python3 bench/nsys_summary.py --csv "$out/timeline.csv" --events "$out/timeline_events.csv" \
      "$captures/trained/engine" "$captures/trained/torch" \
      "$captures/scale/engine" "$captures/scale/torch"
  }
  [ -s "$out/roofline.csv" ] || {
    echo "== roofline $(date +%H:%M:%S)"
    ./bench/nsys_profile.sh "$captures/roofline_trained" "$build/roofline_bench" \
      --model "$trained" > "$out/roofline.log" 2>&1
    ./bench/nsys_profile.sh "$captures/roofline_scale" "$build/roofline_bench" \
      --model "$scale" >> "$out/roofline.log" 2>&1
    python3 bench/roofline.py --csv "$out/roofline.csv" \
      "$captures/roofline_trained" "$captures/roofline_scale"
  }
else
  echo "== sin nsys: no se hacen las lineas de tiempo ni el roofline" >&2
fi

echo "== listo: $(ls "$out"/*.csv | wc -l) CSV en $out"
