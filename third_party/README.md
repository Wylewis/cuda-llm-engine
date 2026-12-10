# Código de terceros

| Archivo | Origen | Para qué se usa |
|---|---|---|
| `cuda_compat/cuda_compat.h` | Repositorio del curso LIA-221, [`ec2/common/cuda_compat.h`](https://github.com/cpjosejesus/lia-221-2026/blob/concurrency-parallelism/ec2/common/cuda_compat.h), commit `1e1b5a4d`. Autor: el docente del curso. | Con `nvcc` es CUDA normal; sin GPU emula con hilos las partes de CUDA que usan los kernels, para compilar y probar el mismo código en cualquier máquina. |
| `reference/model.py` | Repositorio del curso LIA-221, [`final_project/reference/`](https://github.com/cpjosejesus/lia-221-2026/tree/concurrency-parallelism/final_project/reference), commit `1e1b5a4d`. Autor: el docente del curso. | El modelo en PyTorch. Es la especificación del forward: el motor tiene que igualarlo. También define el formato del archivo de pesos. |
| `reference/train.py` | Ídem. | Entrena el modelo con los tokens de `data/train.bin` y `data/val.bin` y guarda las curvas de pérdida. |
| `reference/export.py` | Ídem. | Escribe los pesos en un archivo binario y las salidas de referencia contra las que se prueba el motor; también genera los modelos grandes con pesos al azar. |
| `reference/bench_torch.py` | Ídem. | Los tiempos de PyTorch para los mismos escenarios que mide el proyecto. |

Los archivos están copiados sin modificaciones; `tests/third_party_test.py` comprueba el SHA-256
de cada uno. Lo que el proyecto necesita y este código no trae va en archivos propios, fuera de
esta carpeta.
