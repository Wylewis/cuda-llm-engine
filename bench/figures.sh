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

for csv in results/*/bpe_train.csv; do
  plot "$csv" \
    --title "Tiempo de aprender los merges del corpus en un hilo de CPU" \
    --xlabel "merges aprendidos"
done

for csv in results/*/bpe_encode.csv; do
  plot "$csv" \
    --title "Tiempo de codificar y de decodificar un texto en un hilo de CPU" \
    --xlabel "bytes de texto"
done

for summary in results/*/training/summary.csv; do
  [ -e "$summary" ] || continue
  dir=$(dirname "$summary")
  base_val=$(tail -n 1 "$dir/base_s1337.csv" | cut -d, -f3)
  python3 bench/plot_losses.py "$dir/long_s1337.csv" --summary "$summary" --ymax 2.4 \
    --reference "validación de base_s1337 al terminar=$base_val" \
    --title "Pérdida del modelo con 12 000 pasos de entrenamiento, cuatro veces el presupuesto por defecto"
  python3 bench/plot_losses.py "$dir/mid_s1337.csv" --summary "$summary" --ymax 2.4 \
    --reference "validación de base_s1337 al terminar=$base_val" \
    --title "Pérdida del modelo elegido, entrenado con 6000 pasos"
done

for csv in results/*/prefill.csv; do
  [ -e "$csv" ] || continue
  plot "$csv" \
    --title "Tiempo del prefill según el largo del prompt, en un hilo de CPU" \
    --xlabel "tokens del prompt"
done

for csv in results/*/decode.csv; do
  [ -e "$csv" ] || continue
  plot "$csv" \
    --title "Tiempo de generar un token según el contexto, con y sin KV cache, en un hilo de CPU" \
    --xlabel "tokens que ya hay en el contexto"
  plot "$csv" --view speedup --baseline cpu_seq_no_cache --series cpu_seq \
    --title "Cuántas veces más rápido es generar un token con el KV cache que recalculando la secuencia" \
    --xlabel "tokens que ya hay en el contexto"
  plot "$csv" --series cpu_seq,cpu_seq_window64 --out "$(dirname "$csv")/decode_cache.png" \
    --title "Tiempo de un paso de decode con KV cache, con y sin ventana de 64 tokens" \
    --xlabel "tokens que ya hay en el contexto"
done

kernel_series="cpu_seq kernel=layer_norm,cpu_seq kernel=causal_conv,cpu_seq kernel=linear_qkv"
kernel_series="$kernel_series,cpu_seq kernel=attention,cpu_seq kernel=linear_proj"
kernel_series="$kernel_series,cpu_seq kernel=linear_fc1,cpu_seq kernel=gelu,cpu_seq kernel=linear_fc2"
for csv in results/*/kernels.csv; do
  [ -e "$csv" ] || continue
  plot "$csv" --x rows --series "$kernel_series" \
    --title "Tiempo de cada operación del motor según la cantidad de filas, en un hilo de CPU" \
    --xlabel "filas, una por posición de la secuencia"
done

for csv in results/*/decode_layers.csv; do
  [ -e "$csv" ] || continue
  plot "$csv" --series cpu_seq_per_layer \
    --title "Tiempo por capa de un paso de decode según la cantidad de capas del modelo, en un hilo de CPU" \
    --xlabel "capas del modelo"
done

for csv in results/*/linear.csv; do
  [ -e "$csv" ] || continue
  fc1="reference shape=fc1,unrolled shape=fc1,axpy shape=fc1,axpy_blocked shape=fc1"
  plot "$csv" --x rows --series "$fc1" \
    --title "Tiempo de una capa lineal de 256 a 1024 según cómo se escriba el producto, en un hilo de CPU" \
    --xlabel "filas, una por posición de la secuencia"
  plot "$csv" --x rows --view speedup --baseline "reference shape=fc1" \
    --series "unrolled shape=fc1,axpy shape=fc1,axpy_blocked shape=fc1" \
    --title "Cuántas veces más rápida que la forma directa es cada forma de la capa lineal de 256 a 1024" \
    --xlabel "filas, una por posición de la secuencia"
done

for csv in results/*/prefill_opt.csv; do
  [ -e "$csv" ] || continue
  plot "$csv" \
    --title "Tiempo del prefill con las capas lineales directas y con las rápidas, en un hilo de CPU" \
    --xlabel "tokens del prompt"
  plot "$csv" --view speedup --baseline cpu_seq \
    --title "Cuántas veces más rápido es el prefill con las capas lineales rápidas" \
    --xlabel "tokens del prompt"
done

for csv in results/*/decode_opt.csv; do
  [ -e "$csv" ] || continue
  plot "$csv" --series cpu_seq,cpu_opt,cpu_opt_window64 \
    --title "Tiempo de un paso de decode con KV cache, con las capas lineales directas y con las rápidas" \
    --xlabel "tokens que ya hay en el contexto"
done

for csv in results/*/decode_layers_opt.csv; do
  [ -e "$csv" ] || continue
  plot "$csv" --series cpu_seq_per_layer,cpu_opt_per_layer \
    --title "Tiempo por capa de un paso de decode según la cantidad de capas, con las capas lineales directas y con las rápidas" \
    --xlabel "capas del modelo"
done

for csv in results/*/pool.csv; do
  [ -e "$csv" ] || continue
  dir=$(dirname "$csv")
  series="gelu threads=1,gelu threads=2,gelu threads=4,gelu threads=8,gelu threads=16"
  series="$series,empty threads=2,empty threads=4,empty threads=8,empty threads=16"
  plot "$csv" --x values --out "$dir/pool_gelu.png" --series "$series" \
    --title "Tiempo de la GELU sobre n valores repartida entre hilos: desde qué tamaño conviene repartir" \
    --xlabel "valores"
  plot "$csv" --x threads --view scaling \
    --series "gelu values=4096,gelu values=65536,gelu values=1048576,memory_read megabytes=256" \
    --title "Cuánto se gana con más hilos al calcular (la GELU) y al leer memoria (256 MB)" \
    --xlabel "hilos"
done

for csv in results/*/kernels_threads.csv; do
  [ -e "$csv" ] || continue
  dir=$(dirname "$csv")
  series="by_rows kernel=linear_fc1 rows=256,by_outputs kernel=linear_fc1 rows=256"
  series="$series,by_outputs_shared_lines kernel=linear_fc1 rows=256"
  series="$series,by_pairs kernel=attention rows=256,by_values kernel=gelu rows=256"
  plot "$csv" --x threads --view scaling --series "$series" \
    --title "Cuánto gana cada operación con más hilos, con 256 filas" \
    --xlabel "hilos"
  series="by_rows kernel=linear_fc1 threads=1,by_rows kernel=linear_fc1 threads=8"
  series="$series,by_outputs kernel=linear_fc1 threads=8"
  plot "$csv" --x rows --series "$series" --out "$dir/kernels_threads_rows.png" \
    --title "Tiempo de la capa lineal de 256 a 1024 en un hilo y repartida entre 8, por filas y por salidas" \
    --xlabel "filas, una por posición de la secuencia"
done

for csv in results/*/engine_threads.csv; do
  [ -e "$csv" ] || continue
  dir=$(dirname "$csv")
  plot "$csv" --x threads --view scaling --out "$dir/engine_threads_prefill_scaling.png" \
    --series "prefill tokens=8,prefill tokens=32,prefill tokens=128,prefill tokens=256" \
    --title "Cuánto gana el prefill con más hilos, según el largo del prompt" \
    --xlabel "hilos"
  series="decode context=1,decode context=255"
  series="$series,decode_split_always context=1,decode_split_always context=255"
  plot "$csv" --x threads --series "$series" --out "$dir/engine_threads_decode.png" \
    --title "Tiempo de un paso de decode según los hilos: repartiendo solo cuando conviene y repartiendo siempre" \
    --xlabel "hilos"
done

for csv in results/*/gpu_kernels.csv; do
  [ -e "$csv" ] || continue
  dir=$(dirname "$csv")
  # Con cuantos hilos se midio cpu_mt en esa maquina.
  threads=$(grep -m 1 ',cpu_mt,' "$csv" | sed 's/.*threads=\([0-9]*\).*/\1/')
  for kernel in linear_fc1 layer_norm gelu; do
    case "$kernel" in
      linear_fc1)
        cpu="cpu_seq kernel=$kernel,cpu_opt kernel=$kernel"
        title="Tiempo de la capa lineal de 256 a 1024 en CPU y en su primera versión de GPU, con y sin copias"
        ;;
      layer_norm)
        cpu="cpu_seq kernel=$kernel"
        title="Tiempo del LayerNorm en CPU y en su primera versión de GPU, con un hilo de GPU por fila"
        ;;
      gelu)
        cpu="cpu_seq kernel=$kernel"
        title="Tiempo de la GELU en CPU y en su primera versión de GPU, con y sin copias"
        ;;
    esac
    series="$cpu,cpu_mt kernel=$kernel threads=$threads"
    series="$series,gpu_naive kernel=$kernel,gpu_naive_e2e kernel=$kernel"
    plot "$csv" --x rows --series "$series" --out "$dir/gpu_kernels_$kernel.png" \
      --title "$title" --xlabel "filas, una por posición de la secuencia"
  done
  plot "$csv" --x outputs --series gpu_naive_outputs --out "$dir/gpu_kernels_outputs.png" \
    --title "Tiempo en la GPU de la capa lineal de 1024 entradas con una fila, según cuántas salidas calcula" \
    --xlabel "salidas, un hilo de GPU por cada una"
  plot "$csv" --x inputs --series gpu_naive_inputs --out "$dir/gpu_kernels_inputs.png" \
    --title "Tiempo en la GPU de la capa lineal de 256 filas y 1024 salidas, según cuántas entradas lee cada hilo" \
    --xlabel "entradas que lee cada hilo"
  series="gpu_naive_batch kernel=linear_fc2 rows=1,gpu_naive_batch kernel=linear_fc1 rows=256"
  plot "$csv" --x batch_ms --series "$series" --out "$dir/gpu_kernels_batch.png" \
    --title "Tiempo de un kernel tras 2 s de reposo de la GPU, según cuánto dura cada corrida de lanzamientos seguidos" \
    --xlabel "duración mínima de cada corrida, en ms"
done

for csv in results/*/gpu_attention.csv; do
  [ -e "$csv" ] || continue
  dir=$(dirname "$csv")
  threads=$(grep -m 1 ',cpu_mt,' "$csv" | sed 's/.*threads=\([0-9]*\).*/\1/')
  shape="d_model=1024 window=0"
  plot "$csv" --x tokens --out "$dir/gpu_attention.png" \
    --series "cpu_seq $shape,cpu_mt $shape threads=$threads,gpu_naive $shape,gpu_naive_e2e $shape" \
    --title "Tiempo de la atención completa con d_model 1024 y 16 cabezas, en CPU y en su primera versión de GPU" \
    --xlabel "posiciones de la secuencia"
  series="cpu_mt $shape threads=$threads,cpu_mt d_model=1024 window=128 threads=$threads"
  plot "$csv" --x tokens --out "$dir/gpu_attention_window.png" \
    --series "$series,gpu_naive $shape,gpu_naive d_model=1024 window=128" \
    --title "Tiempo de la atención completa y con ventana de 128, en CPU y en GPU" \
    --xlabel "posiciones de la secuencia"
  plot "$csv" --x tokens --out "$dir/gpu_attention_parts.png" \
    --series "gpu_naive_scores $shape,gpu_naive_softmax $shape,gpu_naive_mix $shape" \
    --title "Tiempo de cada uno de los tres kernels de la atención en la GPU, con d_model 1024" \
    --xlabel "posiciones de la secuencia"
done

for csv in results/*/gpu_prefill.csv; do
  [ -e "$csv" ] || continue
  dir=$(dirname "$csv")
  # La mayor cantidad de hilos que se midio en esa maquina.
  threads=$(grep ',cpu_mt,' "$csv" | sed 's/.*threads=\([0-9]*\).*/\1/' | sort -n | tail -n 1)
  plot "$csv" --x tokens --series "cpu_seq,cpu_opt,cpu_mt threads=$threads,gpu_naive" \
    --title "Tiempo hasta el primer token según el largo del prompt, en CPU y en la primera versión de GPU" \
    --xlabel "tokens del prompt"
  series="gpu_naive_op op=linear_qkv,gpu_naive_op op=linear_proj,gpu_naive_op op=linear_fc1"
  series="$series,gpu_naive_op op=linear_fc2,gpu_naive_op op=layer_norm"
  series="$series,gpu_naive_op op=attention_scores,gpu_naive_op op=attention_softmax"
  plot "$csv" --x tokens --series "$series" --out "$dir/gpu_prefill_ops.png" \
    --title "En qué se va el prefill en la GPU: tiempo de las operaciones más largas, sumando las 6 capas" \
    --xlabel "tokens del prompt"
done

for csv in results/*/gpu_decode.csv; do
  [ -e "$csv" ] || continue
  plot "$csv" --x context --series cpu_opt,gpu_naive,gpu_naive_no_cache \
    --title "Tiempo de generar un token según el contexto: en un hilo de CPU y en la GPU, con y sin KV cache" \
    --xlabel "tokens que ya hay en el contexto"
done

for csv in results/*/gpu_linear.csv; do
  [ -e "$csv" ] || continue
  dir=$(dirname "$csv")
  for shape in fc1 big; do
    case "$shape" in
      fc1) title="Tiempo en la GPU de la capa lineal de 256 a 1024, en su primera versión y con cada paso de optimización" ;;
      big) title="Tiempo en la GPU de la capa lineal de 1024 a 4096, en su primera versión y con cada paso de optimización" ;;
    esac
    plot "$csv" --x rows --out "$dir/gpu_linear_$shape.png" \
      --series "naive shape=$shape,warp shape=$shape,tiled shape=$shape,registers shape=$shape" \
      --title "$title" --xlabel "filas, una por posición de la secuencia"
  done
done

for csv in results/*/gpu_prefill_linear.csv; do
  [ -e "$csv" ] || continue
  threads=$(grep ',cpu_mt,' "$csv" | sed 's/.*threads=\([0-9]*\).*/\1/' | sort -n | tail -n 1)
  plot "$csv" --x tokens --series "cpu_mt threads=$threads,gpu_naive,gpu_opt" \
    --title "Tiempo hasta el primer token con la capa lineal de GPU en su primera versión y optimizada" \
    --xlabel "tokens del prompt"
done

for csv in results/*/gpu_attention_opt.csv; do
  [ -e "$csv" ] || continue
  shape="d_model=1024 window=0"
  threads=$(grep -m 1 ',cpu_mt,' "$csv" | sed 's/.*threads=\([0-9]*\).*/\1/')
  plot "$csv" --x tokens \
    --series "cpu_mt $shape threads=$threads,gpu_naive $shape,gpu_fused $shape,gpu_split $shape" \
    --title "Tiempo de la atención completa con d_model 1024: con la matriz de puntajes en memoria y sin ella" \
    --xlabel "posiciones de la secuencia"
done

for csv in results/*/gpu_prefill_opt.csv; do
  [ -e "$csv" ] || continue
  threads=$(grep ',cpu_mt,' "$csv" | sed 's/.*threads=\([0-9]*\).*/\1/' | sort -n | tail -n 1)
  plot "$csv" --x tokens \
    --series "cpu_mt threads=$threads,gpu_naive,gpu_linear,gpu_layer_norm,gpu_attention,gpu_opt" \
    --title "Tiempo hasta el primer token en la GPU, agregando una optimización por vez" \
    --xlabel "tokens del prompt"
done

for csv in results/*/gpu_decode_opt.csv; do
  [ -e "$csv" ] || continue
  plot "$csv" --x context \
    --series "cpu_opt,gpu_naive,gpu_linear,gpu_layer_norm,gpu_attention,gpu_opt" \
    --title "Tiempo de generar un token en la GPU, agregando una optimización por vez" \
    --xlabel "tokens que ya hay en el contexto"
done

for csv in results/*/gpu_sampling.csv; do
  [ -e "$csv" ] || continue
  series="cpu_sorted mode=top_p,cpu_heap mode=top_p,cpu_heap_e2e mode=top_p"
  plot "$csv" --x rows --series "$series,gpu mode=top_p,gpu_e2e mode=top_p" \
    --title "Tiempo de elegir el próximo token con top-p = 0,9 en la CPU y en la GPU, según las filas" \
    --xlabel "filas de logits"
done

for csv in results/*/gpu_batch.csv; do
  [ -e "$csv" ] || continue
  plot "$csv" --x batch \
    --series "gpu_one_by_one context=32,gpu_one_by_one context=255,gpu_batch context=32,gpu_batch context=255" \
    --title "Tiempo de agregar un token a cada secuencia: todas en un mismo paso, o de a una" \
    --xlabel "secuencias"
done

for csv in results/*/server_overhead.csv; do
  [ -e "$csv" ] || continue
  plot "$csv" --x threads --series "count_atomic,count_mutex,count_per_thread" \
    --title "Tiempo de que cada hilo sume una vez en el contador de métricas, según cuántos hilos suman" \
    --xlabel "hilos"
done

for csv in results/*/server.csv; do
  [ -e "$csv" ] || continue
  series="gpu_queue_p50 clients=64,gpu_first_token_p95 clients=64"
  plot "$csv" --x slots --series "$series,gpu_total_p50 clients=64,gpu_total_p95 clients=64" \
    --title "Cuánto espera cada respuesta con 64 clientes, según los lugares del lote" \
    --xlabel "lugares del lote"
done

for csv in results/*/bpe_threads.csv; do
  [ -e "$csv" ] || continue
  plot "$csv" --x threads --series "train_cpu_mt merges=768,encode_cpu_mt merges=768" \
    --title "Tiempo de aprender 768 merges del corpus y de codificarlo entero, según los hilos" \
    --xlabel "hilos"
done

for csv in results/*/gpu_bpe.csv; do
  [ -e "$csv" ] || continue
  plot "$csv" --x bytes --series "encode_cpu_seq,encode_cpu_mt,encode_gpu" \
    --title "Tiempo de codificar un texto según su tamaño, en la CPU y en la GPU" \
    --xlabel "bytes del texto"
done

for csv in results/*/scale.csv; do
  [ -e "$csv" ] || continue
  dir=$(dirname "$csv")
  shape="d_model=1024 layers=12 window=0"
  # La CPU se midio en la primera tanda y la GPU se repitio dejandola enfriar. Una
  # maquina que se midio una sola vez tiene todo en el mismo archivo.
  first="$dir/scale_first.csv"
  [ -e "$first" ] || first=$csv
  both=$(mktemp)
  head -n 1 "$csv" > "$both"
  grep '_cpu_' "$first" >> "$both"
  grep '_gpu_' "$csv" >> "$both"
  threads=$(grep ',prefill_cpu_mt,' "$both" | sed 's/.*threads=\([0-9]*\).*/\1/' | sort -n | tail -n 1)
  series="prefill_cpu_seq $shape,prefill_cpu_mt $shape threads=$threads"
  plot "$both" --x tokens --out "$dir/scale_prefill.png" \
    --series "$series,prefill_gpu_naive $shape,prefill_gpu_opt $shape" \
    --title "Tiempo hasta el primer token del modelo de 154 millones de parámetros, según el largo del prompt" \
    --xlabel "tokens del prompt"
  plot "$both" --x context --out "$dir/scale_decode.png" \
    --series "decode_cpu_opt $shape,decode_gpu_naive $shape,decode_gpu_opt $shape" \
    --title "Tiempo de generar un token con el modelo de 154 millones de parámetros, según el contexto" \
    --xlabel "tokens que ya hay en el contexto"
  rm -f "$both"
done

for csv in results/*/scoreboard.csv; do
  [ -e "$csv" ] || continue
  dir=$(dirname "$csv")
  python3 bench/plot_scoreboard.py --maquina "$(basename "$dir")" --out "$dir/scoreboard.png"
done

for csv in results/*/timeline.csv; do
  [ -e "$csv" ] || continue
  python3 bench/plot_timeline.py "$csv" --view run
  python3 bench/plot_timeline.py "$csv" --view step
done

for csv in results/*/roofline.csv; do
  [ -e "$csv" ] || continue
  python3 bench/plot_roofline.py "$csv"
done

for csv in results/*/gpu_crossover.csv; do
  [ -e "$csv" ] || continue
  python3 bench/plot_crossover.py "$csv"
done

for csv in results/*/server_latency.csv; do
  [ -e "$csv" ] || continue
  python3 bench/plot_latency.py "$csv"
done
