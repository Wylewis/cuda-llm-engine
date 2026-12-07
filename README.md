# cuda-llm-engine

Motor de inferencia y servidor para un modelo de lenguaje pequeño, escrito desde cero en C++ y
CUDA: todo lo que ocurre entre el texto que envía un usuario y la respuesta generada.

Es el proyecto final de Computación Concurrente, Paralela y Distribuida (LIA-221). El enunciado y
el código de referencia en PyTorch están en el
[repositorio del curso](https://github.com/cpjosejesus/lia-221-2026/tree/concurrency-parallelism/final_project).

## Estado

En desarrollo. Por ahora el repositorio contiene el entorno de desarrollo y la estructura de
compilación y pruebas; cada parte del proyecto entra por su propio pull request.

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

## Entorno de desarrollo

En Windows con Docker Desktop y una GPU NVIDIA:

```
build.cmd       construye la imagen tinyllm-dev (una sola vez)
dev.cmd         abre una terminal Linux con la GPU; esta carpeta se ve como /workspace
dev.cmd tsan    lo mismo, preparada para ThreadSanitizer (dentro: tsan-run ./programa)
```

La imagen trae CUDA 12.1 (`nvcc`, `compute-sanitizer`), g++ 10, CMake, Nsight Systems y
PyTorch 2.5.1 para ejecutar el código de referencia.
