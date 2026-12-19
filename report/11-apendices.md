# Apéndices

## Cómo se repite todo

```
cmake -S . -B build && cmake --build build                          emulación, sin GPU
cmake -S . -B build-cuda -DUSE_CUDA=ON && cmake --build build-cuda  con nvcc
./run_all_tests.sh                                                  las pruebas
./bench/run_all.sh <maquina>                                        todas las mediciones
python3 tools/prepare_corpus.py                                     descarga el corpus
./bench/figures.sh                                                  las figuras, desde los CSV
python3 report/build.py                                             este reporte
./tools/demo.sh                                                     la demo, en tres escenas
```

El comando de cada medición está en el `README.md`, en la sección Benchmarks, y en su entrada del registro. El cuaderno
`notebooks/colab.ipynb` hace todos esos pasos desde un repositorio recién clonado.

La demo está grabada en [`docs/demo.mp4`](../docs/demo.mp4): un minuto y medio, con las tres escenas de `tools/demo.sh` en la RTX 3060 Ti.

## El entorno

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 3060 Ti, 8 GB, controlador 596.49 |
| CPU | AMD Ryzen 7 3700X, 8 núcleos y 16 hilos, 32 GB de RAM |
| Sistema | Windows 10, Docker sobre WSL 2 |
| Compiladores | `nvcc` de CUDA 12.1 y g++ 10.5 |
| Opciones | `-O3 -ffp-contract=off -falign-loops=64`, sin `-march=native` |
| PyTorch | 2.5.1 con CUDA 12.1; `tokenizers` 0.23.3 |
| Perfilador | Nsight Systems 2023.1.2 |

## Los datos crudos

Cada medición dejó un CSV en [`results/rtx3060ti/`](../results/rtx3060ti) con la mediana, los cuartiles, el mínimo y el
máximo, y el entorno en cada fila. Las tablas de los capítulos 1 y 5 salen de esos archivos cada vez que se arma el
reporte. Las figuras también.
