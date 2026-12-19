# cuda-llm-engine

Motor de inferencia y servidor para un modelo de lenguaje pequeño, escrito desde cero en C++ y
CUDA: todo lo que ocurre entre el texto que envía un usuario y la respuesta generada.

Es el proyecto final de Computación Concurrente, Paralela y Distribuida (LIA-221). El enunciado y
el código de referencia en PyTorch están en el
[repositorio del curso](https://github.com/cpjosejesus/lia-221-2026/tree/concurrency-parallelism/final_project).

## Estado

Están completos el tokenizador, el motor en CPU y en GPU, la elección del próximo token, el servidor, las mediciones y el reporte, que
es [`report/report.pdf`](report/report.pdf). El motor da los mismos tokens que PyTorch en todos los prompts de referencia, con el modelo
entrenado y con los grandes. La demo está grabada en [`docs/demo.mp4`](docs/demo.mp4), y su guion está en [`docs/demo.md`](docs/demo.md).
Cada parte del proyecto entró por su propio pull request.

## Qué construye

| Parte | Qué hace |
|---|---|
| Tokenizador | BPE a nivel de bytes: aprende los merges del corpus en la GPU, codifica y decodifica |
| Motor | El forward de un transformer decoder-only con kernels CUDA propios, prefill y decode con KV cache |
| Sampling | Greedy, temperatura, top-k y top-p |
| Servidor | Muchos hilos cliente envían prompts; un solo hilo es dueño de la GPU, agrupa las peticiones activas y responde por un `std::future` |
| Reporte | CPU secuencial, CPU multihilo, GPU y PyTorch comparados kernel por kernel y de extremo a extremo |

No se usan cuBLAS, CUB, Thrust ni cuDNN: cada operación tiene su kernel, su versión en CPU y un
test que las compara.

## Compilar y probar

Sin GPU, los mismos archivos `.cu` se compilan como C++ sobre la emulación del curso
(`third_party/cuda_compat/cuda_compat.h`):

```
mkdir build && cd build
cmake .. && make
ctest
```

Con una GPU NVIDIA, `cmake -DUSE_CUDA=ON ..` compila esos archivos con `nvcc`.

`./run_all_tests.sh` hace las dos cosas: construye y prueba la emulación y, si encuentra `nvcc`,
también la versión con CUDA. Las opciones `-DENABLE_TSAN=ON` y `-DENABLE_ASAN=ON` instrumentan la
emulación con ThreadSanitizer o AddressSanitizer.

Las opciones del compilador son fijas y las mismas en todas las mediciones: `-O3`, sin
`-march=native`, y dos que salieron de medir. `-ffp-contract=off` hace que dos formas de la
misma cuenta den los mismos bits en cualquier compilador. `-falign-loops=64` evita que un
kernel mida distinto según en qué lugar del ejecutable quedó. El porqué de cada una está en la
entrada 9 de la [bitácora](docs/bitacora.md).

## Tokenizador

BPE a nivel de bytes: el vocabulario son los 256 bytes más un token por cada merge aprendido del
corpus, 1024 en total. La versión de un hilo es la referencia. La de varios hilos, que es la que usa
`bpe`, aprende exactamente los mismos merges 5 veces más rápido y codifica el corpus 7 veces más rápido. La de
GPU, con `bpe --gpu`, los aprende en 0,53 segundos, 45 veces más rápido que un hilo. Para un prompt conviene la CPU.

```
python3 tools/prepare_corpus.py                                        descarga el corpus en data/corpus.txt
./build/bpe train data/corpus.txt 768 models/tinystories/merges.txt    aprende los merges
./build/bpe encode models/tinystories/merges.txt data/corpus.txt data/tokens.bin
./build/bpe decode models/tinystories/merges.txt data/tokens.bin data/vuelta.txt
```

El corpus es el archivo de validación de
[TinyStories V2](https://huggingface.co/datasets/roneneldan/TinyStories): 27 630 cuentos cortos en
inglés, 22,1 MB, con licencia CDLA-Sharing-1.0. No se versiona; el script lo descarga de una
revisión fija y comprueba su SHA-256. Los merges aprendidos sí están en el repositorio, en
[`models/tinystories/merges.txt`](models/tinystories/merges.txt).

Las reglas que fijan qué merges se aprenden:

- Se cuentan todos los pares de tokens vecinos, también los que se solapan.
- Se fusiona el par más frecuente; en un empate, el de menor par de IDs.
- El par elegido se reemplaza de izquierda a derecha, sin solaparse.
- Cada cuento termina con el byte 0, que hace de fin de texto y nunca se fusiona con sus vecinos:
  el vocabulario no tiene lugar para un token especial.

Los tokens se guardan como `uint16` little-endian, el formato que lee el entrenamiento de
referencia del curso.

## Datos de entrenamiento

El modelo se entrena con los tokens que produce este tokenizador. Los del corpus entero
(`data/tokens.bin`, el `bpe encode` de arriba) se separan en dos archivos:

```
python3 tools/split_tokens.py data/tokens.bin data/train.bin data/val.bin
```

| Archivo | Para qué | Tokens | Cuentos |
|---|---|---|---|
| `data/train.bin` | Entrenar | 5 852 144 | 24 884 |
| `data/val.bin` | Medir la pérdida en texto que el modelo no vio | 650 137 | 2 746 |

La validación son los últimos cuentos del corpus, como mucho el 10 % de los tokens. El corte cae
en un fin de cuento, para que ninguno de los dos archivos empiece a mitad de uno. No se
versionan: con el mismo corpus y los mismos merges salen idénticos, y su SHA-256 está en la
[bitácora](docs/bitacora.md#corpus).

El modelo en PyTorch, su entrenamiento y la exportación de los pesos son el código de referencia
del curso, copiado sin modificaciones en [`third_party/reference/`](third_party/reference).
`model.py` es la especificación: el motor tiene que dar las mismas salidas.

## Modelo

La configuración inicial del enunciado: `d_model` 256, 6 capas, 4 cabezas y contexto de 256
tokens, 5,08 millones de parámetros. El modelo entrenado está en
[`models/tinystories/`](models/tinystories):

| Archivo | Qué es |
|---|---|
| `weights.bin` | Los pesos en FP32, 20,3 MB, en el formato que define `third_party/reference/model.py` |
| `reference.json` | Cinco prompts de 1, 8, 32, 128 y 256 tokens, con los logits de su última posición y los tokens que el modelo genera a continuación. El motor se prueba contra este archivo |
| `config.json` | La configuración del modelo y las opciones con que se entrenó |
| `merges.txt` | Los merges del tokenizador |

Se entrenó en la RTX 3060 Ti con 6000 pasos, el doble del presupuesto por defecto, en 6,9
minutos. Su pérdida sobre el archivo de validación es de 1,84 nats por token. Con el doble de
pasos el modelo empieza a memorizar el archivo de entrenamiento y la validación empeora; cómo se
eligió está en la entrada 4 de la [bitácora](docs/bitacora.md).

Lo que escribe a partir de `whole family.`, eligiendo siempre el token más probable:

> One day, a little girl named Lily came to the family. She saw the family with pretty pictures.
> She wanted to make them happy. She said, "Let's make a big picture with the family!"

Para entrenarlo y exportarlo de nuevo, con `data/train.bin` y `data/val.bin` ya generados:

```
python3 third_party/reference/train.py --data data --out runs/mid_s1337 --vocab-size 1024 --steps 6000
./tools/export_model.sh runs/mid_s1337 tinystories
python3 tools/show_reference.py models/tinystories/reference.json models/tinystories/merges.txt
```

El último comando muestra como texto los prompts de referencia y lo que el modelo genera. Otro
entrenamiento no tiene por qué dar los mismos pesos, y por eso los que se usan están en el
repositorio. `./bench/training_bench.sh <maquina>` repite los seis entrenamientos de la
comparación y `bench/plot_losses.py` dibuja la curva de pérdida de cada uno.

## Motor

El forward del modelo en C++, en la CPU y en la GPU ([`src/engine/`](src/engine)). El motor de
CPU hace el cálculo de dos maneras que dan lo mismo: el forward completo de una secuencia, y por partes con
un KV cache, con un prefill del prompt y un paso de decode por cada token nuevo. La versión de
un hilo es la referencia del motor: la de varios hilos y los kernels de GPU se comparan contra
ella.

```
./build/generate models/tinystories "Once upon a time" 60
```

Continúa el texto eligiendo cada vez el token más probable:

> Once upon a time, a little girl named Sue found the perfect box under her bed. She was very
> happy and wanted to show her mom. Sue opened the box and found a pretty doll.

Con el prompt vacío escribe un cuento desde el principio y se detiene cuando el modelo lo
cierra. Para que elija al azar, con temperatura, top-k y top-p:

```
./build/generate --temperature 0.8 --top-k 50 --top-p 0.9 --seed 5 models/tinystories "Once upon a time" 60
```

La misma semilla da el mismo texto. El número al azar de cada token depende solo de la semilla y de
su posición, así que la CPU y la GPU eligen lo mismo.

La prueba de que el motor está bien es que da lo mismo que PyTorch. `reference_test` compara,
para cada prompt de referencia, los logits de la última posición y los tokens generados:

| Modelo | Mayor error en los logits | Relativo al mayor logit | Tokens generados |
|---|---:|---:|---|
| El entrenado, 5 prompts | 1,4 · 10⁻⁵ | 8,9 · 10⁻⁷ | 201 de 201 iguales |
| Tres modelos mínimos con pesos al azar, 12 prompts | 6,0 · 10⁻⁸ | 2,4 · 10⁻⁷ | 150 de 150 iguales |

Los modelos grandes del enunciado, con pesos al azar, también coinciden: con `d_model` de 512 a 1 024,
hasta 12 capas y 2 048 posiciones, sin ventana y con ventanas de 128 y 512, los motores de CPU y de GPU dan
todos los tokens de PyTorch, con un error relativo de 2,5 · 10⁻⁶ como mucho. No están en el repositorio, porque el
más grande ocupa 618 MB. Se generan y se comparan así, y hace falta PyTorch:

```
./tools/export_scale_models.sh
./build/reference_test export/scale_*
./build-cuda/gpu_reference_test export/scale_*
```

Los modelos mínimos de [`tests/fixtures/`](tests/fixtures) cubren lo que el entrenado no usa,
como la ventana deslizante. La prueba exige menos de 10⁻⁴ de error absoluto y de 10⁻⁵ relativo,
diez veces menos que lo que propone el enunciado; el detalle está en la entrada 5 de la
[bitácora](docs/bitacora.md).

Las capas lineales, donde se va casi todo el tiempo, están escritas de dos formas. La directa
calcula cada salida como un producto escalar y es la referencia. La rápida recorre la matriz
traspuesta de a una entrada sobre todas las salidas, y de a cuatro filas por pasada; hace las
mismas sumas en el mismo orden, así que da los mismos logits bit a bit, y una prueba lo exige.
`generate` usa la rápida.

El motor también reparte cada operación entre varios hilos. Un pool propio
([`thread_pool.h`](src/engine/thread_pool.h)) crea los hilos una vez; para cada operación
despierta con una `condition_variable` solo a los que tienen trabajo y espera con otra a que
terminen. Las capas lineales y el LayerNorm se reparten por filas, la atención por pares de
fila y cabeza y la GELU por tramos de valores. Cada salida la calcula un solo hilo con las
mismas sumas, así que los logits son los mismos bit a bit con cualquier cantidad de hilos. Una
operación se reparte solo si a cada hilo le toca más trabajo que lo que cuesta despertarlo:
por eso un prompt largo usa todos los hilos y un paso de decode de una secuencia, uno solo.

Los primeros kernels de GPU están en [`gpu_kernels.cu`](src/engine/gpu_kernels.cu): los
embeddings, el LayerNorm, la convolución, la capa lineal, la GELU, la suma y la atención. Son la
primera versión correcta de cada uno, la más directa: los lazos de afuera de la versión de CPU
pasan a ser hilos de GPU, uno por salida, y cada hilo hace su cuenta leyendo todo de la memoria
global. La atención son tres kernels que se pasan por ahí la matriz de puntajes entera. Contra
esta versión se mide después cada optimización. `gpu_kernels_test` compara cada kernel
con su versión de CPU. En la emulación tienen que dar los mismos bits. En la GPU no pueden:
`nvcc` funde cada multiplicación con la suma que le sigue en una sola instrucción, que redondea
una vez en lugar de dos, y `erff` es otra implementación. Ahí la prueba calcula para cada
salida cuánto puede apartarse, a partir de cuántos redondeos caben en su cuenta, y exige que
quede dentro; los embeddings y la suma, que no multiplican, tienen que ser idénticos también
en la GPU.

El motor de GPU ([`gpu_engine.h`](src/engine/gpu_engine.h)) une esos kernels: guarda los pesos y
todos los resultados intermedios en la GPU, y por cada secuencia un KV cache; recibe los tokens
de un prompt, o uno solo, y devuelve sus logits. `generate --gpu` lo usa. Las versiones optimizadas
están aparte, en [`gpu_opt_kernels.cu`](src/engine/gpu_opt_kernels.cu), con todos sus pasos; el
motor las usa salvo que se le pida la primera versión, que es como se mide cuánto aportan. `gpu_reference_test` lo compara con PyTorch, con los mismos límites que el de CPU:

| Modelo | Mayor error en los logits | Relativo al mayor logit | Tokens iguales |
|---|---:|---:|---|
| El entrenado, 5 prompts | 1,2 · 10⁻⁵ | 8,3 · 10⁻⁷ | 201 de 201 |
| Tres modelos mínimos con pesos al azar, 12 prompts | 6,0 · 10⁻⁸ | 2,4 · 10⁻⁷ | 150 de 150 |

Los tokens se comprueban con un solo forward sobre el prompt seguido de lo que generó PyTorch:
en cada posición, el más probable tiene que ser el que PyTorch eligió. Y además generándolos de
a uno. `decode_batch` agrega un token a varias secuencias en un mismo paso, cada una con su KV cache,
su posición y su forma de elegir: lanza los mismos kernels que para una sola, y por eso con 64
secuencias rinde entre 26 y 32 veces más que de a una. `profile` hace la misma pasada marcando con eventos CUDA cuándo termina cada operación.

## Servidor

Muchos hilos cliente piden continuar un texto y un solo hilo, el planificador, es dueño de la GPU
([`src/server/`](src/server)). `submit` deja la petición en una cola y devuelve enseguida un
`std::future`. La cola es un `deque` detrás de un mutex, con una `condition_variable` donde duerme el
planificador cuando no tiene nada que hacer. En cada vuelta:

1. Toma de la cola las peticiones que entren en los lugares libres. Solo espera si no hay ninguna activa.
2. Hace el prefill de cada una y elige su primer token.
3. Hace un paso de decode para todas las activas a la vez.
4. Entrega las que terminaron y libera sus lugares.

Las peticiones entran y salen entre un paso y otro, sin esperar a que termine el lote entero. Cada respuesta
trae cuánto esperó en la cola, cuánto tardó su primer token y cuánto tardó en total. Los contadores del
servidor son atómicos: otro hilo los escribe cada cierto tiempo sin detener al planificador. Si una petición
falla, el error le llega solo a quien la mandó.

```
./build-cuda/serve --clients 4 --requests 3 --slots 4 models/tinystories
./build/serve --cpu models/tinystories
```

La demo son tres escenas de ese programa, con una pausa entre una y otra: 16 clientes con la GPU, los mismos con un solo lugar en el
lote, y con el motor de CPU. Está grabada en la RTX 3060 Ti y dura un minuto y medio:

![La demo del servidor, grabada en la RTX 3060 Ti](docs/demo.gif)

El mismo video, para descargar, es [`docs/demo.mp4`](docs/demo.mp4). Cómo se grabó y el guion para presentarla en vivo están en
[`docs/demo.md`](docs/demo.md).

```
demo.cmd              en Windows, dentro del contenedor
./tools/demo.sh       en Linux, con build-cuda
```

`server_test` usa un modelo de mentira cuya respuesta depende de todo lo que recibió, así que dos
peticiones mezcladas o un paso de más darían otro texto. Comprueba también el orden exacto en que las
peticiones entran y salen. Corre con ThreadSanitizer sin ninguna carrera.

## Contra PyTorch

Los siete escenarios del enunciado, con los mismos pesos, en FP32 y en la misma RTX 3060 Ti. Más de 1 en las dos últimas
columnas quiere decir que el motor es más rápido:

|  | Qué se mide | Tamaño | Motor | PyTorch | Compilado | PyTorch / motor | El mejor de los dos / motor |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| S1 | Un token más, modelo entrenado | lote 1, contexto 32 | 695 µs | 6,19 ms | 3,02 ms | 8,9 | 4,3 |
| S1 | Un token más, modelo entrenado | lote 1, contexto 256 | 745 µs | 6,02 ms | 3,25 ms | 8,1 | 4,4 |
| S2 | Un token más, modelo grande | lote 1, contexto 2 048 | 4,64 ms | 11,0 ms | 7,69 ms | 2,4 | 1,7 |
| S2 | Un token más, modelo grande | lote 16, contexto 2 048 | 28,0 ms | 35,8 ms | 35,0 ms | 1,3 | 1,3 |
| S3 | Primer token, modelo grande | largo 512 | 95,0 ms | 25,0 ms | 24,8 ms | 0,26 | 0,26 |
| S3 | Primer token, modelo grande | largo 2 048 | 480 ms | 141 ms | 146 ms | 0,29 | 0,29 |
| S4 | Atención completa | largo 512 | 773 µs | 305 µs | 411 µs | 0,39 | 0,39 |
| S4 | Atención completa | largo 1 024 | 3,34 ms | 866 µs | 980 µs | 0,26 | 0,26 |
| S4 | Atención completa | largo 2 048 | 13,8 ms | 2,88 ms | 2,81 ms | 0,21 | 0,20 |
| S4 | Atención con ventana de 128 | largo 512 | 386 µs | 515 µs | 648 µs | 1,3 | 1,3 |
| S4 | Atención con ventana de 128 | largo 1 024 | 775 µs | 1,63 ms | 1,98 ms | 2,1 | 2,1 |
| S4 | Atención con ventana de 128 | largo 2 048 | 1,55 ms | 5,29 ms | 6,23 ms | 3,4 | 3,4 |
| S5 | Elegir con top-p | lote 1 | 134 µs | 496 µs | 511 µs | 3,7 | 3,7 |
| S5 | Elegir con top-p | lote 64 | 135 µs | 466 µs | 514 µs | 3,5 | 3,5 |
| S6 | Aprender 768 merges | 22,1 MB de texto | 532 ms | 10,4 s | — | 20 | 20 |
| S7 | Servidor con 16 clientes | prompt 64, 64 nuevos | 13 039 tokens/s | 2 504 tokens/s | — | 5,2 | 5,2 |

![Cuántas veces más rápido es cada uno en los siete escenarios](results/rtx3060ti/scoreboard.png)

El motor gana donde hay poco trabajo por operación, porque lanza menos kernels y le cuesta menos lanzarlos. PyTorch gana los
prompts largos del modelo grande: su producto de matrices llega al 55 % de lo nominal de la tarjeta y el nuestro, al 13. También
gana por el doble el paso de 16 secuencias del modelo grande cuando el contexto es corto, un caso que la tabla no tiene. Y el 20 de
S6 es contra `tokenizers` como la llama el script del curso, con el corpus en un solo texto: con los cuentos por separado usa sus hilos
y la ventaja es de 2,2 veces. El porqué de cada renglón está en las entradas 23, 24 y 27 de la [bitácora](docs/bitacora.md). Para repetirlo hacen falta PyTorch y
`pip install tokenizers`:

```
./tools/export_scale_models.sh
./build-cuda/scoreboard_bench --csv results/<maquina>/scoreboard.csv
./build-cuda/scoreboard_bench --side cpu --runs 10 --warmup 1 --csv results/<maquina>/scoreboard_cpu.csv
./bench/torch_scoreboard.sh <entrenado>.pt export/scale_1024x12/model.pt data/corpus.txt results/<maquina>/torch_scoreboard.csv
python3 bench/torch_kernels.py --csv results/<maquina>/torch_kernels.csv
python3 bench/hf_tokenizers_bench.py --csv results/<maquina>/hf_tokenizers.csv
python3 report/build.py --tabla pytorch
```

### Roofline

Qué tan cerca está cada operación de lo mejor que permite la tarjeta, que lee 422 GB/s y hace 17 608 GFLOP/s:

![Cada operación del motor en el roofline](results/rtx3060ti/roofline.png)

Las capas lineales del decode llegan al 93 % del techo con el modelo grande: las frena la memoria y casi no queda qué ganar. Con 16
secuencias el techo sube 16 veces y el motor se queda en el 8 %; en el prefill, en el 11. La entrada 25 de la bitácora tiene las
cuentas. Se repite con:

```
./bench/nsys_profile.sh runs/nsys/roofline_trained build-cuda/roofline_bench --model models/tinystories
./bench/nsys_profile.sh runs/nsys/roofline_scale build-cuda/roofline_bench --model export/scale_1024x12
python3 bench/roofline.py --csv results/<maquina>/roofline.csv runs/nsys/roofline_trained runs/nsys/roofline_scale
```

### Líneas de tiempo

El motor marca lo que hace con rangos de NVTX, `tokenize`, `prefill`, `decode` y `sample`, para verlo con Nsight Systems. Un paso de
decode, kernel por kernel:

![Un paso de decode del motor y de PyTorch, kernel por kernel](results/rtx3060ti/timeline_step.png)

Con una petición y el modelo entrenado la tarjeta calcula el 38 % del tiempo y espera el resto; en PyTorch, el 8 %. Con el modelo
grande y 16 secuencias el motor la ocupa el 98 %, y aun así pierde: no tiene un buen kernel para una capa lineal de pocas filas. Las
capturas (`.nsys-rep`) no están en el repositorio porque pesan 60 MB. Se vuelven a hacer así:

```
./bench/timeline.sh build-cuda models/tinystories <entrenado>.pt runs/nsys/trained
./bench/timeline.sh build-cuda export/scale_1024x12 export/scale_1024x12/model.pt runs/nsys/scale
python3 bench/nsys_summary.py --csv results/<maquina>/timeline.csv --events results/<maquina>/timeline_events.csv \
  runs/nsys/trained/engine runs/nsys/trained/torch runs/nsys/scale/engine runs/nsys/scale/torch
```

## Benchmarks

Cada benchmark es un ejecutable terminado en `_bench` que responde una pregunta:

| Benchmark | Pregunta |
|---|---|
| `launch_overhead_bench` | Cuánto cuesta lanzar un kernel y copiar sus datos, frente al trabajo que hace |
| `bpe_train_bench` | Cuánto tarda aprender los merges del corpus |
| `bpe_encode_bench` | A qué velocidad se codifica y se decodifica un texto, según su tamaño |
| `bpe_threads_bench` | Cuánto gana el tokenizador con varios hilos, al aprender y al codificar, y en qué paso se va el tiempo |
| `gpu_bpe_bench` | Cuánto tarda la GPU en aprender los merges, de dos maneras, y desde qué tamaño de texto conviene codificar ahí |
| `prefill_bench` | Cuánto tarda el prefill, el tiempo hasta el primer token, según el largo del prompt |
| `decode_bench` | Cuánto cuesta generar un token según el contexto, con y sin KV cache y con ventana |
| `kernels_bench` | Cuánto tarda cada operación del motor y qué parte del prefill y del decode se lleva |
| `decode_layers_bench` | Si el costo por capa de un paso de decode cambia cuando los pesos no entran en la caché |
| `linear_bench` | Cuánto tarda una capa lineal según cómo se escriba el producto: la forma directa y tres pasos de optimización |
| `pool_bench` | Cuánto cuesta repartir un trabajo entre hilos y desde qué tamaño conviene |
| `kernels_threads_bench` | Cuánto gana cada operación del motor al repartirse entre hilos, según las filas y la forma de repartir |
| `engine_threads_bench` | Cuánto gana el motor entero con varios hilos, en el prefill y en el decode |
| `gpu_kernels_bench` | Desde cuántas filas le gana cada kernel de GPU, en su primera versión, a la CPU: solo el kernel y contando las copias |
| `gpu_crossover_bench` | Desde cuántas filas le gana a la CPU cada kernel que usa hoy el motor, solo y contando las copias |
| `gpu_linear_bench` | Cuánto aporta cada paso de optimización de la capa lineal en la GPU, según las filas |
| `gpu_attention_bench` | Cuánto tarda la atención en la GPU según el largo de la secuencia, completa y con ventana |
| `gpu_sampling_bench` | Cuánto cuesta elegir el próximo token en la CPU y en la GPU, según cuántas filas haya |
| `gpu_prefill_bench` | Cuánto tarda el primer token con el motor de GPU según el largo del prompt, y en qué operaciones se va |
| `gpu_decode_bench` | Cuánto cuesta generar un token en la GPU según el contexto, con y sin KV cache y con ventana |
| `gpu_batch_bench` | Cuántos tokens por segundo salen cuando varias secuencias avanzan en el mismo paso, y cuánta memoria ocupan |
| `scale_bench` | Cuánto tardan los modelos grandes, según el largo, la ventana, el tamaño y cuántas secuencias van juntas |
| `scoreboard_bench` | Cuánto tarda el motor en los siete escenarios que se comparan con PyTorch; con `--side cpu`, el motor de CPU en los mismos casos |
| `server_overhead_bench` | Cuánto agregan la cola, los futures y las métricas del servidor, con atómicos y con un mutex |
| `server_bench` | Cuántos tokens por segundo entrega el servidor y cuánto espera cada cliente, según cuántos clientes y lugares hay |
| `timeline_bench` | Qué parte del tiempo la tarjeta calcula, copia o espera, con una petición y con 16; se corre con `bench/timeline.sh` |
| `roofline_bench` | Cuánto puede leer y calcular la tarjeta, y qué parte de eso logra cada operación del motor |

```
./build-cuda/launch_overhead_bench --csv results/<maquina>/launch_overhead.csv
./build/bpe_train_bench --runs 10 --warmup 1 --csv results/<maquina>/bpe_train.csv
./build/bpe_encode_bench --runs 10 --warmup 1 --csv results/<maquina>/bpe_encode.csv
./build/bpe_threads_bench --runs 5 --warmup 1 --csv results/<maquina>/bpe_threads.csv
./build-cuda/gpu_bpe_bench --runs 10 --warmup 1 --csv results/<maquina>/gpu_bpe.csv
./build/prefill_bench --csv results/<maquina>/prefill.csv
./build/decode_bench --csv results/<maquina>/decode.csv
./build/kernels_bench --csv results/<maquina>/kernels.csv
./build/decode_layers_bench --csv results/<maquina>/decode_layers.csv
./build/linear_bench --csv results/<maquina>/linear.csv
./build/pool_bench --csv results/<maquina>/pool.csv
./build/kernels_threads_bench --csv results/<maquina>/kernels_threads.csv
./build/engine_threads_bench --csv results/<maquina>/engine_threads.csv
./build-cuda/gpu_kernels_bench --csv results/<maquina>/gpu_kernels.csv
./build-cuda/gpu_crossover_bench --csv results/<maquina>/gpu_crossover.csv
./build-cuda/gpu_linear_bench --csv results/<maquina>/gpu_linear.csv
./build-cuda/gpu_attention_bench --csv results/<maquina>/gpu_attention.csv
./build-cuda/gpu_sampling_bench --csv results/<maquina>/gpu_sampling.csv
./build-cuda/gpu_prefill_bench --csv results/<maquina>/gpu_prefill.csv
./build-cuda/gpu_decode_bench --csv results/<maquina>/gpu_decode.csv
./build-cuda/gpu_batch_bench --csv results/<maquina>/gpu_batch.csv
./build-cuda/scale_bench --runs 10 --warmup 1 --seq-runs 1 --csv results/<maquina>/scale.csv
./build/server_overhead_bench --csv results/<maquina>/server_overhead.csv
./build-cuda/server_bench --runs 10 --warmup 1 --csv results/<maquina>/server.csv
./build-cuda/server_bench --latencies results/<maquina>/server_latency.csv
```

Los del motor se corren desde la raíz del repositorio, porque leen el modelo de
`models/tinystories`. Los de prefill, decode y operaciones miden el motor de dos maneras:
`cpu_seq`, con las capas lineales en su forma directa, y `cpu_opt`, con la forma rápida. En
`results/`, los archivos de esos benchmarks que terminan en `_opt` traen las dos series; los
que no, son de antes de que existiera la forma rápida. `pool_bench` y los dos que terminan en
`_threads_bench` miden con 1, 2, 4... hilos, hasta los que tenga la máquina.

Cada número es la mediana de 20 corridas tras 3 de calentamiento, y se reporta con mínimo,
cuartiles y máximo. Los benchmarks del tokenizador y del servidor, que tardan segundos por corrida, se
corren con 10 corridas tras 1 de calentamiento. La GPU se mide con eventos CUDA y la CPU con
`std::chrono::steady_clock`. Una operación de pocos microsegundos se repite dentro de cada corrida
hasta que dura al menos 2 ms. El CSV lleva en cada fila el entorno: GPU, driver, versión de CUDA,
CPU y compilador.

En la GPU cada corrida dura al menos 20 ms de lanzamientos seguidos, y antes de medir la
tarjeta trabaja medio segundo. Hace falta porque el controlador le baja el reloj cuando tiene
poco trabajo: tras un reposo el mismo kernel midió hasta 9,5 veces más lento, y la tarjeta
tardó más de 200 ms de trabajo seguido en salir del reloj bajo (entrada 11 de la
[bitácora](docs/bitacora.md)). También lo baja cuando pasa de unos 85 °C, y entonces el mismo prefill tardó
30 % más: antes de cada medición el arnés espera a que se enfríe (entrada 22). `--min-batch-ms` cambia la duración de las corridas en los dos
lados.

`ctest` corre cada benchmark con `--quick` solo para comprobar que sigue funcionando: esos
tiempos no valen, y los de la emulación sin GPU tampoco.

`bench/plot.py` convierte el CSV de un benchmark en una figura:

```
python3 bench/plot.py results/<maquina>/launch_overhead.csv
python3 bench/plot.py results/<maquina>/launch_overhead.csv --view speedup --baseline cpu_seq
```

La primera forma dibuja la mediana de cada variante con su rango entre cuartiles como banda y,
debajo, ese rango como porcentaje de la mediana. La segunda dibuja cuántas veces más rápida que
una variante de referencia es cada una de las demás. Una tercera, `--view scaling`, dibuja
cuántas veces más rápida es cada variante que ella misma en su primer punto, junto a la recta
de lo ideal: es la de los barridos de hilos. El pie de cada figura lleva el entorno de la
medición, tomado del CSV. Necesita `matplotlib`, que ya está en la imagen de desarrollo.
`./bench/figures.sh` regenera todas las figuras de `results/`.

![Tiempo de una operación sobre n elementos en un hilo de CPU, en GPU contando solo el kernel y en GPU con sus copias](results/rtx3060ti/launch_overhead.png)

La primera medición, sobre una operación tan barata como `out[i] = scale * x[i] + y[i]`: lanzar
un kernel cuesta unos 8,5 µs aunque no haga nada (7,1 medido después, con corridas más
largas), y con las copias de ida y vuelta la GPU no le gana a un hilo de CPU en ningún tamaño.

![Tiempo de generar un token según el contexto, con y sin KV cache, en un hilo de CPU](results/rtx3060ti/decode.png)

El motor en un hilo de CPU, con el modelo entrenado: genera un token cada 3,5 a 3,9 ms. Con 255
tokens en el contexto, el KV cache lo hace 228 veces más rápido que recalcular la secuencia. Un
prompt de 256 tokens tarda 0,92 s en dar su primer token. Más del 92 % del tiempo se va en los
productos contra las matrices de pesos.

![Tiempo de un paso de decode con KV cache, con las capas lineales directas y con las rápidas](results/rtx3060ti/decode_opt.png)

Con la forma rápida de las capas lineales, en el mismo hilo y con las mismas instrucciones: la
capa sola corre 8 veces más rápido, de 3,1 a 25 GFLOP/s; un token sale cada 1,3 a 1,7 ms y el
prompt de 256 tokens da su primer token en 0,19 s. El motor gana menos que la capa porque más
de la mitad de cada paso de decode ya es traer los 20 MB de pesos desde la memoria.

![Cuánto gana el prefill con más hilos, según el largo del prompt](results/rtx3060ti/engine_threads_prefill_scaling.png)

Con varios hilos, en los 8 núcleos de la misma máquina: el prompt de 256 tokens da su primer
token en 34,5 ms con 16 hilos, 5,5 veces más rápido que con uno, y con 8 hilos las capas
lineales llegan hasta 150 GFLOP/s. Un paso de decode no gana nada: repartir una operación
cuesta entre 52 y 253 µs, según los hilos, y cada operación de un paso dura 41 o menos.

![Tiempo de la capa lineal de 256 a 1024 en CPU y en su primera versión de GPU, con y sin copias](results/rtx3060ti/gpu_kernels_linear_fc1.png)

Los primeros kernels de GPU, contra esa CPU. En las capas lineales, que son más del 90 % del
tiempo del modelo, la primera versión empata con los 8 hilos cuando hay 256 filas: de 135 a
141 GFLOP/s contra 141 a 149. Con 16 y 64 filas gana de 1,3 a 3 veces, y con una fila pierde
contra un solo hilo, porque cada hilo de GPU hace sus productos uno tras otro y tarda 37 µs.
La GELU gana 65 veces y la convolución 8,9; el LayerNorm, con un hilo de GPU por fila, no
gana en ningún tamaño. Contando las copias casi nada gana: cada una cuesta unos 30 µs.
Sumando sus kernels, un paso de decode daría 2,1 ms contra 0,54 de un hilo de CPU. Es el
punto de partida: lo que la frena, y por dónde seguir, está en la entrada 11 de la bitácora.

![Tiempo hasta el primer token según el largo del prompt, en CPU y en la primera versión de GPU](results/rtx3060ti/gpu_prefill.png)

El prefill completo en la GPU, con la atención incluida y contando las copias: un prompt de 256
tokens da su primer token en 22,5 ms, 1,48 veces más rápido que con los 16 hilos de CPU y 40 más
que en su forma directa en un hilo. Empata con la CPU en 4 tokens y la mayor ventaja, 2,8 veces,
la tiene con 32. Las capas lineales son el 77 % de ese tiempo y la atención, el 8.

![Tiempo de la atención completa y con ventana de 128, en CPU y en GPU](results/rtx3060ti/gpu_attention_window.png)

![Tiempo hasta el primer token en la GPU, agregando una optimización por vez](results/rtx3060ti/gpu_prefill_opt.png)

El mismo prefill con los kernels optimizados, agregados de a uno: la capa lineal en la memoria
compartida y en registros, el LayerNorm con un warp por fila, la atención sin su matriz de puntajes
y menos lanzamientos. El prompt de 256 tokens pasa de 22,5 a 3,1 ms, 10,7 veces más rápido que la
CPU con 16 hilos, y generar un token, de 2,2 a 0,66 ms, entre 2,2 y 2,6 veces más rápido que la CPU.

![Tiempo de agregar un token a cada secuencia, todas en un mismo paso o de a una](results/rtx3060ti/gpu_batch.png)

Varias secuencias en un mismo paso de decode: con 16 tarda solo 20 % más que con una, porque el
tiempo se va en lanzar kernels y se lanzan los mismos. Con 64 y poco contexto salen 43 000 tokens por
segundo, 32 veces más que haciéndolas de a una y 68 veces más que un hilo de CPU.

![Cuánto espera cada respuesta con 64 clientes, según los lugares del lote](results/rtx3060ti/server.png)

El servidor entero, con clientes que mandan una petición tras otra: 1 422 tokens por segundo con un cliente,
13 550 con 16 y 23 056 con 64. Con 16 clientes la mitad de las respuestas llega completa en menos de 55 ms, y el
primer token en menos de 2. Con menos lugares que clientes la GPU rinde lo mismo, pero casi todo el tiempo de cada
respuesta es espera en la cola.

![Tiempo hasta el primer token del modelo de 154 millones de parámetros, según el largo del prompt](results/rtx3060ti/scale_prefill.png)

El modelo más grande del enunciado, con 154 millones de parámetros y pesos al azar: un prompt de 2 048 tokens da
su primer token en 0,49 s, 12 veces más rápido que la CPU con 16 hilos. La primera versión de los kernels tarda
12,4 s, el doble que la CPU.

La atención sola, con la forma de los modelos grandes del enunciado: con 2 048 posiciones tarda
54 ms en la GPU, 138 en la CPU con 16 hilos y 1,6 s en uno. Una ventana de 128 la hace 8,3 veces
más rápida en la GPU, lo mismo que se ahorra en productos.

Qué se midió, qué se esperaba y qué se concluyó está en la
[bitácora de experimentos](docs/bitacora.md); los datos crudos y las figuras, en `results/`.

## Repetir todo

[`notebooks/colab.ipynb`](notebooks/colab.ipynb) hace todo desde cero: clona el repositorio, lo compila, corre las pruebas, repite las
mediciones y arma con ellas las tablas del reporte. Se abre en Colab, con una GPU T4, desde
<https://colab.research.google.com/github/Wylewis/cuda-llm-engine/blob/main/notebooks/colab.ipynb>.

Los mismos pasos, a mano:

```
./run_all_tests.sh                                                         compila y prueba, sin GPU y con nvcc
python3 tools/prepare_corpus.py                                            descarga el corpus
./build/bpe encode models/tinystories/merges.txt data/corpus.txt data/tokens.bin
python3 tools/weights_to_torch.py models/tinystories export/tinystories/model.pt
./tools/export_scale_models.sh 1024x12                                     el modelo grande, con pesos al azar
./bench/run_all.sh <maquina>                                               todas las mediciones, en results/<maquina>/
python3 report/build.py --maquina <maquina> --tabla principal              una tabla, con esos datos
```

`run_all.sh` no repite una medición cuyo CSV ya está, así que se puede cortar y seguir. Con `RUNS=3` hace una pasada de prueba. Las
tablas y las figuras del reporte son las de `results/rtx3060ti/`; las de otra máquina quedan en su carpeta.

## Reporte

El reporte es [`report/report.pdf`](report/report.pdf): no pasa de 25 páginas, con las tablas, los gráficos y un renglón por cada
experimento. Las 31 entradas completas del registro, con sus figuras y lo que salió mal en cada una, están en
[`docs/bitacora.md`](docs/bitacora.md).

Se vuelve a armar con un comando, que necesita `pip install typst` y pandoc 3.1.2 o más nuevo. Si el del sistema es más viejo,
alcanza con `pip install pypandoc-binary`:

```
python3 report/build.py        deja el PDF en report/report.pdf
```

Los capítulos están en [`report/`](report), y las tablas salen de los CSV de `results/` cada vez que se arma. El PDF lleva escrita una
huella de sus fuentes, que son el texto, la plantilla y las figuras. `report_test` la compara con la de ahora, así que el PDF del
repositorio no puede quedar atrás de lo que dice el código. La misma prueba comprueba que no pase de 25 páginas y que el capítulo del
registro tenga un renglón por cada entrada de la bitácora.

## Entorno de desarrollo

En Windows con Docker Desktop y una GPU NVIDIA:

```
build.cmd       construye la imagen tinyllm-dev (una sola vez)
dev.cmd         abre una terminal Linux con la GPU; esta carpeta se ve como /workspace
dev.cmd tsan    lo mismo, preparada para ThreadSanitizer (dentro: tsan-run ./programa)
```

La imagen trae CUDA 12.1 (`nvcc`, `compute-sanitizer`), g++ 10, CMake, Nsight Systems y
PyTorch 2.5.1 para ejecutar el código de referencia.
