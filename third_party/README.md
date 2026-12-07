# Código de terceros

| Archivo | Origen | Para qué se usa |
|---|---|---|
| `cuda_compat/cuda_compat.h` | Repositorio del curso LIA-221, [`ec2/common/cuda_compat.h`](https://github.com/cpjosejesus/lia-221-2026/blob/concurrency-parallelism/ec2/common/cuda_compat.h), commit `1e1b5a4d`. Autor: el docente del curso. | Con `nvcc` es CUDA normal; sin GPU emula con hilos las partes de CUDA que usan los kernels, para compilar y probar el mismo código en cualquier máquina. |

El archivo está copiado sin modificaciones. Lo que el proyecto necesita y esa cabecera no trae va
en archivos propios, fuera de esta carpeta.
