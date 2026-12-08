# Bitácora de experimentos

Cada medición del proyecto responde una pregunta que se escribe antes de medir, junto con lo que
se esperaba. Aquí queda una entrada por experimento, en el orden en que se hicieron, incluidos los
que no cambiaron nada o salieron al revés de lo esperado.

Los datos crudos y las figuras de cada entrada están en `results/<máquina>/`. Las figuras se
regeneran desde los CSV con `./bench/figures.sh`.

## Máquinas

| Nombre | GPU | CPU | Sistema |
|---|---|---|---|
| `rtx3060ti` | NVIDIA GeForce RTX 3060 Ti, 8 GB | AMD Ryzen 7 3700X, 8 núcleos y 16 hilos | Windows 10, Docker sobre WSL 2, CUDA 12.1, driver 596.49 |

## 1. Costo fijo de lanzar un kernel y de copiar sus datos

- **Fecha:** 2026-12-07
- **Benchmark:** `launch_overhead_bench`
- **Máquina:** `rtx3060ti`
- **Datos:** [`results/rtx3060ti/launch_overhead.csv`](../results/rtx3060ti/launch_overhead.csv)
- **Figuras:** [`launch_overhead.png`](../results/rtx3060ti/launch_overhead.png) y
  [`launch_overhead_speedup.png`](../results/rtx3060ti/launch_overhead_speedup.png)

### Pregunta

¿Cuánto cuesta lanzar un kernel y copiar sus datos, frente al trabajo que hace? ¿Desde cuántos
elementos conviene la GPU?

Importa porque el modelo es chico: con `d_model` 256, cada kernel de un paso de decode hace poco
trabajo, y un costo fijo por lanzamiento puede pesar más que el cálculo.

### Qué esperaba

Escrito antes de medir en la GPU:

- Lanzar un kernel vacío cuesta entre 5 y 20 µs. WSL 2 debería sumar algo frente a un Linux nativo.
- El tiempo del kernel solo se mantiene plano, cerca de ese piso, hasta unos 100 000 elementos, y
  después crece en proporción a `n`. Con 2²⁴ elementos son 201 MB de tráfico de memoria: a los
  448 GB/s nominales de la tarjeta, no menos de 0,45 ms.
- La CPU con un hilo tarda cerca de 0,1 ns por elemento mientras los datos caben en caché, y cerca
  de 1 ns por elemento cuando ya no caben.
- Cruce contando solo el kernel: entre 2¹⁵ y 2¹⁸ elementos.
- Contando las copias la GPU no gana en ningún tamaño: la operación es tan barata como copiar, y
  copiar por PCIe es más lento que leer la RAM desde la CPU.

### Qué se compara

La misma operación, `out[i] = scale * x[i] + y[i]` sobre `float`, con `n` de 2¹⁰ a 2²⁴:

| Variante | Qué mide |
|---|---|
| `cpu_seq` | Un lazo en un hilo de CPU |
| `gpu_kernel` | Solo el kernel: los datos ya están en la GPU y el resultado se queda ahí |
| `gpu_end_to_end` | Copiar `x` e `y` a la GPU, ejecutar el kernel y copiar `out` de vuelta |
| `gpu_empty_launch` | Un kernel vacío, con un bloque de un hilo |

Fijo en todas: bloques de 256 hilos, memoria del host paginable, `cudaMemcpy` síncrono, `-O3` sin
`-march=native`.

### Cómo se midió

Mediana de 20 corridas tras 3 de calentamiento. Cada corrida repite la operación hasta durar al
menos 2 ms y el tiempo se divide entre las repeticiones. La GPU se mide con eventos CUDA y la CPU
con `std::chrono::steady_clock`. En cada tamaño se comprueba, en la misma corrida, que la GPU
devuelve lo mismo que la CPU con tolerancia 1e-6.

```
./build-cuda/launch_overhead_bench --csv results/rtx3060ti/launch_overhead.csv
```

### Resultado

Lanzar un kernel vacío tarda 8,5 µs de mediana (mínimo 8,0 y máximo 10,1).

Medianas en microsegundos. Las dos últimas columnas dicen cuántas veces más rápida es la GPU que
la CPU; por debajo de 1 gana la CPU.

| n | `cpu_seq` | `gpu_kernel` | `gpu_end_to_end` | CPU / kernel | CPU / con copias |
|---:|---:|---:|---:|---:|---:|
| 2¹⁰ = 1 024 | 0,132 | 8,47 | 88,0 | 0,02 | 0,00 |
| 2¹¹ | 0,258 | 8,49 | 88,7 | 0,03 | 0,00 |
| 2¹² | 0,515 | 8,77 | 103,3 | 0,06 | 0,00 |
| 2¹³ | 1,02 | 8,41 | 96,0 | 0,12 | 0,01 |
| 2¹⁴ | 2,04 | 8,56 | 100,0 | 0,24 | 0,02 |
| 2¹⁵ | 4,09 | 8,54 | 149,7 | 0,48 | 0,03 |
| 2¹⁶ = 65 536 | 8,37 | 8,62 | 187,2 | 0,97 | 0,04 |
| 2¹⁷ | 17,1 | 8,63 | 281,6 | 1,98 | 0,06 |
| 2¹⁸ | 34,5 | 9,76 | 431,9 | 3,53 | 0,08 |
| 2¹⁹ | 75,0 | 18,7 | 697,1 | 4,01 | 0,11 |
| 2²⁰ = 1 048 576 | 227,1 | 33,8 | 1 318 | 6,71 | 0,17 |
| 2²¹ | 1 354 | 63,8 | 2 991 | 21,2 | 0,45 |
| 2²² | 2 868 | 124,8 | 6 104 | 23,0 | 0,47 |
| 2²³ | 5 669 | 246,0 | 11 916 | 23,0 | 0,48 |
| 2²⁴ = 16 777 216 | 11 342 | 488,2 | 23 610 | 23,2 | 0,48 |

Dispersión: el rango entre cuartiles es el 2 % de la mediana en la fila típica y queda por debajo
del 6 % en todas menos una (`gpu_end_to_end` con 1 024 elementos, 12 %). En una segunda corrida
completa las medianas cambiaron menos del 1 % en la fila típica; el cambio mayor fue de 12 %, en
`cpu_seq` con 2²¹ elementos.

![Tiempo de la operación en un hilo de CPU, en GPU contando solo el kernel y en GPU con sus copias, de 2¹⁰ a 2²⁴ elementos](../results/rtx3060ti/launch_overhead.png)

Los dos ejes son logarítmicos. `gpu_kernel` queda pegado al costo de un lanzamiento vacío hasta
2¹⁷ elementos y recién después crece con `n`; `cpu_seq` lo cruza en 2¹⁶. `gpu_end_to_end` queda
por encima de `cpu_seq` en todos los tamaños. El quiebre de `cpu_seq` entre 2²⁰ y 2²¹ es el
salto que se comenta en la conclusión.

A esta escala la banda del rango entre cuartiles no se llega a ver, y por eso el panel inferior
lo muestra como porcentaje de la mediana. En `gpu_kernel` es de 3 a 6 % mientras el tiempo es el
costo fijo del lanzamiento y baja a 1 % desde 2²⁰, cuando ya domina el trabajo. En `cpu_seq` no
pasa de 1,6 % hasta 2¹⁹ y sube a 5 % en 2²⁰, el último tamaño antes del salto.

![Cuántas veces más rápida que un hilo de CPU es la GPU, con y sin las copias](../results/rtx3060ti/launch_overhead_speedup.png)

La misma medición como cociente contra `cpu_seq`: por encima de la línea gana la GPU. Contando
solo el kernel la cruza en 2¹⁶ y se estabiliza en 23×; con las copias se estabiliza en 0,48×,
sin llegar a cruzarla.

### Conclusión

Lo esperado se cumplió:

| Esperaba | Medí |
|---|---|
| Lanzamiento vacío entre 5 y 20 µs | 8,5 µs |
| Kernel plano hasta unos 100 000 elementos | Plano, entre 8,4 y 8,8 µs, hasta 131 072 |
| No menos de 0,45 ms con 2²⁴ elementos | 0,49 ms: 412 GB/s, el 92 % del ancho de banda nominal |
| CPU a 0,1 ns por elemento en caché y 1 ns fuera | 0,13 ns y 0,68 ns |
| Cruce entre 2¹⁵ y 2¹⁸, contando solo el kernel | En 2¹⁶ empatan; desde 2¹⁷ gana la GPU |
| Con copias la GPU no gana nunca | No gana: en el mejor caso la CPU es 2,1 veces más rápida |

Lo que no había previsto:

- **Cada copia tiene un costo fijo de unos 26 µs en promedio**, tres veces un lanzamiento. Con
  1 024 elementos el kernel tarda 8,5 µs y la versión con sus tres copias 88 µs.
- **El salto de la CPU entre 2²⁰ y 2²¹:** con el doble de elementos tarda seis veces más. Mi
  explicación es la caché: los tres arreglos pasan de 12 MB a 24 MB y el Ryzen 3700X tiene 16 MB
  de L3 por grupo de cuatro núcleos. No lo verifiqué con contadores. Por eso el 23× de la GPU con
  `n` grande no es solo mérito de la GPU: parte es la CPU quedándose sin caché.

Con `n` grande las copias van a 8,7 GB/s, contra los 17,8 GB/s con que la CPU recorre los mismos
datos en RAM: la operación cuesta menos que traerla y llevarla.

Qué significa para el motor:

- Los datos tienen que vivir en la GPU. Pesos y KV cache se quedan ahí; por paso solo cruzan los
  tokens de entrada y el token elegido, o los logits.
- Por debajo de unos 100 000 elementos el tiempo de un kernel no depende del trabajo que hace:
  es el costo fijo. Un paso de decode con batch 1 debería quedar cerca de ese régimen, porque una
  capa lineal de 256 × 256 son 65 536 pesos; se comprobará al medir el motor. Si es así, ahí
  importa cuántos kernels se lanzan más que lo rápido que es cada uno, y conviene fusionar kernels
  y atender varias peticiones por lanzamiento.

Un límite de la medición: los lanzamientos se encolan uno tras otro, así que los 8,5 µs son el
costo por lanzamiento sin separar cuánto pone el host y cuánto la GPU.

### Siguiente

- Repetir en la T4 de Colab, que corre sobre Linux nativo: dice cuánto de los 8,5 µs y de los
  26 µs se debe a WSL 2.
- Probar memoria fijada (`cudaMallocHost`) para las copias.
- Separar en el lanzamiento la parte del host de la parte de la GPU con `nsys` en Colab.
- Decidir si la línea base de CPU se compila con `-march=native` antes de medir el motor en CPU.
