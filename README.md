# cuda-llm-engine

Motor de inferencia y servidor para un modelo de lenguaje pequeño, escrito desde cero en C++ y
CUDA: todo lo que ocurre entre el texto que envía un usuario y la respuesta generada.

Es el proyecto final de Computación Concurrente, Paralela y Distribuida (LIA-221). El enunciado y
el código de referencia en PyTorch están en el
[repositorio del curso](https://github.com/cpjosejesus/lia-221-2026/tree/concurrency-parallelism/final_project).

## Estado

En desarrollo. Por ahora el repositorio contiene el entorno de desarrollo, la estructura de
compilación y pruebas, el arnés de benchmarks con el script que grafica sus resultados, el
tokenizador en un hilo de CPU, el código de referencia del curso y los pasos que producen los
tokens con que se entrena el modelo; cada parte del proyecto entra por su propio pull request.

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

## Tokenizador

BPE a nivel de bytes: el vocabulario son los 256 bytes más un token por cada merge aprendido del
corpus, 1024 en total. Por ahora corre en un hilo de CPU. Esa versión es la referencia: la de
varios hilos y la de GPU tienen que aprender exactamente los mismos merges.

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

## Benchmarks

Cada benchmark es un ejecutable terminado en `_bench` que responde una pregunta:

| Benchmark | Pregunta |
|---|---|
| `launch_overhead_bench` | Cuánto cuesta lanzar un kernel y copiar sus datos, frente al trabajo que hace |
| `bpe_train_bench` | Cuánto tarda aprender los merges del corpus |
| `bpe_encode_bench` | A qué velocidad se codifica y se decodifica un texto, según su tamaño |

```
./build-cuda/launch_overhead_bench --csv results/<maquina>/launch_overhead.csv
./build/bpe_train_bench --runs 10 --warmup 1 --csv results/<maquina>/bpe_train.csv
./build/bpe_encode_bench --runs 10 --warmup 1 --csv results/<maquina>/bpe_encode.csv
```

Cada número es la mediana de 20 corridas tras 3 de calentamiento, y se reporta con mínimo,
cuartiles y máximo. Los benchmarks del tokenizador, que tardan segundos por corrida, se corren con
10 corridas tras 1 de calentamiento. La GPU se mide con eventos CUDA y la CPU con
`std::chrono::steady_clock`. Una operación de pocos microsegundos se repite dentro de cada corrida
hasta que dura al menos 2 ms. El CSV lleva en cada fila el entorno: GPU, driver, versión de CUDA,
CPU y compilador.

`ctest` corre cada benchmark con `--quick` solo para comprobar que sigue funcionando: esos
tiempos no valen, y los de la emulación sin GPU tampoco.

`bench/plot.py` convierte el CSV de un benchmark en una figura:

```
python3 bench/plot.py results/<maquina>/launch_overhead.csv
python3 bench/plot.py results/<maquina>/launch_overhead.csv --view speedup --baseline cpu_seq
```

La primera forma dibuja la mediana de cada variante con su rango entre cuartiles como banda y,
debajo, ese rango como porcentaje de la mediana. La segunda dibuja cuántas veces más rápida que
una variante de referencia es cada una de las demás. El pie de cada figura lleva el entorno de la
medición, tomado del CSV. Necesita `matplotlib`, que ya está en la imagen de desarrollo.
`./bench/figures.sh` regenera todas las figuras de `results/`.

![Tiempo de una operación sobre n elementos en un hilo de CPU, en GPU contando solo el kernel y en GPU con sus copias](results/rtx3060ti/launch_overhead.png)

La primera medición, sobre una operación tan barata como `out[i] = scale * x[i] + y[i]`: lanzar
un kernel cuesta unos 8,5 µs aunque no haga nada, y con las copias de ida y vuelta la GPU no le
gana a un hilo de CPU en ningún tamaño.

Qué se midió, qué se esperaba y qué se concluyó está en la
[bitácora de experimentos](docs/bitacora.md); los datos crudos y las figuras, en `results/`.

## Entorno de desarrollo

En Windows con Docker Desktop y una GPU NVIDIA:

```
build.cmd       construye la imagen tinyllm-dev (una sola vez)
dev.cmd         abre una terminal Linux con la GPU; esta carpeta se ve como /workspace
dev.cmd tsan    lo mismo, preparada para ThreadSanitizer (dentro: tsan-run ./programa)
```

La imagen trae CUDA 12.1 (`nvcc`, `compute-sanitizer`), g++ 10, CMake, Nsight Systems y
PyTorch 2.5.1 para ejecutar el código de referencia.
