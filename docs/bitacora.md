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
| `mac` | Ninguna de NVIDIA | Apple M5 Pro | macOS 26, Apple clang 21. Es donde se escribe el código: sirve para comprobar que los resultados no dependen de la arquitectura, y sus tiempos no se reportan |

## Corpus

El archivo de validación de [TinyStories V2](https://huggingface.co/datasets/roneneldan/TinyStories):
cuentos cortos en inglés escritos con GPT-4, con licencia CDLA-Sharing-1.0. Lo descarga y lo
prepara `tools/prepare_corpus.py`, de una revisión fija del repositorio.

| | |
|---|---|
| Cuentos | 27 630, cada uno terminado con el byte 0 |
| Tamaño | 22 104 748 bytes |
| SHA-256 de `data/corpus.txt` | `ac3a314963fa0c1f5292b2ca7e442926d1ebd35eb66ca2e5902e705d558cbffc` |
| SHA-256 de `models/tinystories/merges.txt` | `fe02838c9c54576a21eb522956d81f71a897bd537c831a9d3804ebb40cdfa0cc` |

### Tokens de entrenamiento y validación

El corpus codificado con los 768 merges son 6 502 281 tokens (`data/tokens.bin`, SHA-256
`f7b8a3729c44fa3949223d2c2adbd7ec9188b8e3423d97db2bf66a3f24664367`). `tools/split_tokens.py` deja
para validación los últimos cuentos, como mucho el 10 % de los tokens, y corta en un fin de
cuento.

| | Entrenamiento | Validación |
|---|---|---|
| Archivo | `data/train.bin` | `data/val.bin` |
| Tokens | 5 852 144 (90,0 %) | 650 137 (10,0 %) |
| Cuentos | 24 884 | 2 746 |
| Tokens por cuento | 235 | 237 |
| Bytes por token | 3,40 | 3,39 |
| Tokens distintos | 855 | 840 |
| SHA-256 | `47e2dc7d4aa518873544f2a6161ea40527a7837006c63256288e9c9ead0b4452` | `a5241e00c0ad3e404341133030816010d39eb3234b72c25542ad1507603ab308` |

- **Las dos partes se parecen:** los bytes por token y el largo de los cuentos difieren menos de
  1 %. Todos los tokens de la validación aparecen también en el entrenamiento.
- **El modelo ve 855 de los 1024 tokens del vocabulario.** De los 169 que nunca aparecen, 165 son
  valores de byte que el corpus no tiene. Otros dos son los bytes `E2` y `80`, que en este corpus
  siempre van juntos (el comienzo de las comillas y rayas tipográficas en UTF-8) y quedan dentro
  de un merge. Los dos últimos son los merges 312 (`hey `) y 463 (`toge`), que siempre terminan
  dentro de otro posterior: `They ` y `together`.
- **Con el presupuesto por defecto del entrenamiento de referencia** (3000 pasos de 32 secuencias
  de 256 tokens) el modelo ve 24,6 millones de tokens: 4,2 veces el archivo de entrenamiento.
- **Las dos partes reconstruyen el corpus:** decodificadas y puestas una tras otra dan
  `data/corpus.txt` byte a byte.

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

## 2. Cuánto tarda aprender los merges en un hilo de CPU

- **Fecha:** 2026-12-09
- **Benchmark:** `bpe_train_bench`
- **Máquina:** `rtx3060ti`
- **Datos:** [`results/rtx3060ti/bpe_train.csv`](../results/rtx3060ti/bpe_train.csv)
- **Figura:** [`bpe_train.png`](../results/rtx3060ti/bpe_train.png)

### Pregunta

¿Cuánto tarda el tokenizador en aprender 256, 512 y 768 merges del corpus con un solo hilo?

Es la línea base de todo lo que venga después en el tokenizador: la versión con hilos y la de GPU
tienen que aprender exactamente los mismos merges, y se miden contra este tiempo.

### Qué esperaba

Escrito antes de medir sobre el corpus:

- Cada merge recorre el texto dos veces: una para contar los pares y otra para reemplazar el
  elegido. Estimo entre 2,5 y 5 ns por token y por merge entre las dos pasadas. La de contar es la
  más cara, porque incrementa contadores salteados en una tabla de 4 MB que no entra en la caché
  L2.
- El texto se acorta con cada merge, así que el tiempo crece menos que la cantidad de merges:
  512 merges deberían costar unas 1,6 veces lo que 256, y 768 unas 2 veces.
- En total: de 9 a 18 s para 256 merges, de 14 a 28 s para 512 y de 18 a 36 s para 768.
- Con 768 merges, entre 3 y 4 bytes por token: es inglés sencillo con un vocabulario chico.
  Con 256 merges, entre 2,2 y 2,6.

### Qué se compara

Una sola variante, `cpu_seq`: el entrenamiento completo en un hilo, para 256, 512 y 768 merges
sobre el corpus entero. Cada merge son tres pasos: contar todos los pares vecinos en una tabla,
elegir el más frecuente y reemplazarlo en el texto.

Fijo en todas: `-O3` sin `-march=native`; la tabla de conteo tiene un contador de 32 bits por cada
par posible del vocabulario final, así que mide 1 MB con 256 merges, 2,4 MB con 512 y 4 MB con 768.

### Cómo se midió

Mediana de 10 corridas tras 1 de calentamiento. Cada corrida es un entrenamiento completo, de 8 a
20 s; el enunciado admite menos corridas en los casos lentos de un hilo si se dice cuántas. Reloj:
`std::chrono::steady_clock`.

En la misma corrida se comprueba que salieron todos los merges pedidos, que los de una cantidad
son el comienzo de los de la siguiente y que el texto codificado que deja el entrenamiento,
decodificado, es idéntico al corpus.

```
python3 tools/prepare_corpus.py
./build/bpe_train_bench --runs 10 --warmup 1 --csv results/rtx3060ti/bpe_train.csv
```

Después de las medianas, el benchmark repite una vez el entrenamiento de 768 merges con el reloj
alrededor de cada paso. Esa corrida no va al CSV: es una sola y solo dice cómo se reparte el
tiempo.

### Resultado

| Merges | Tiempo, mediana | Entre cuartiles | ms por merge | Tokens al terminar | Bytes por token |
|---:|---:|---:|---:|---:|---:|
| 256 | 8,71 s | 8,62 a 8,85 s | 34,0 | 9 177 819 | 2,41 |
| 512 | 14,37 s | 14,25 a 14,42 s | 28,1 | 7 392 380 | 2,99 |
| 768 | 20,48 s | 20,39 a 20,56 s | 26,7 | 6 502 281 | 3,40 |

Dispersión: el rango entre cuartiles es el 2,6 %, el 1,2 % y el 0,8 % de la mediana. En una
corrida completa anterior las medianas fueron 8,48, 14,65 y 20,47 s: cambios de 2,7 %, 1,9 % y
menos de 0,1 %.

![Tiempo de aprender 256, 512 y 768 merges del corpus en un hilo de CPU](../results/rtx3060ti/bpe_train.png)

El texto se acorta con cada merge, así que el trabajo real no es la cantidad de merges sino los
tokens que se recorren: la suma de la longitud del texto antes de cada merge.

| Merges | Tokens recorridos | Longitud media del texto | ns por token recorrido |
|---:|---:|---:|---:|
| 256 | 3,10 × 10⁹ | 55 % de la inicial | 2,81 |
| 512 | 5,19 × 10⁹ | 46 % | 2,77 |
| 768 | 6,96 × 10⁹ | 41 % | 2,94 |

Cómo se reparte el tiempo, en la corrida aparte de 768 merges:

| Paso | Tiempo | Parte | ns por token recorrido |
|---|---:|---:|---:|
| Contar los pares | 15,81 s | 72,7 % | 2,27 |
| Elegir el par | 0,60 s | 2,7 % | |
| Reemplazarlo | 5,33 s | 24,5 % | 0,77 |

Los primeros merges que aprende son `"e "`, `"d "`, `"th"`, `" a"`, `". "`, `"t "`, `"y "` y
`"s "`; los últimos, `", and the "`, `"ge "`, `"don't "`, `"uck"`, `". We "` y `"el "`.

### Conclusión

| Esperaba | Medí |
|---|---|
| 256 merges en 9 a 18 s | 8,7 s: 3 % por debajo del rango |
| 512 merges en 14 a 28 s | 14,4 s |
| 768 merges en 18 a 36 s | 20,5 s |
| Entre 2,5 y 5 ns por token y por merge | Entre 2,8 y 2,9 ns |
| Contar es la pasada más cara | 72,7 % del tiempo: 2,27 ns por token, frente a 0,77 de reemplazar |
| 512 merges cuestan 1,6 veces lo que 256 | 1,65 veces |
| 768 merges cuestan 2 veces lo que 256 | 2,35 veces |
| Entre 3 y 4 bytes por token con 768 merges | 3,40 |
| Entre 2,2 y 2,6 bytes por token con 256 | 2,41 |

Lo que no se cumplió es cuánto más cuestan 768 merges que 256: 2,35 veces y no 2.

- **La mayor parte se explica por los tokens recorridos**, que son 2,24 veces más. Supuse que
  durante los primeros 256 merges el texto mediría en promedio el 62 % de su longitud inicial, y
  mide el 55 %: los primeros merges lo acortan más rápido de lo que pensé y los siguientes, menos.
  De 256 a 768 merges el texto solo pasa de 9,2 a 6,5 millones de tokens.
- **El 5 % restante** es que con 768 merges cada token recorrido cuesta 2,94 ns y con 256 cuesta
  2,81. Mi explicación es la tabla de conteo, que mide 4 MB en un caso y 1 MB en el otro; no lo
  verifiqué.

Qué significa para lo que sigue:

- **El tiempo está en contar.** Es un histograma sobre una tabla de hasta un millón de contadores
  y se lleva tres cuartos del entrenamiento: es lo primero que tiene que resolver la versión con
  hilos y la de GPU.
- **Elegir el par no pesa en la CPU**, con 0,8 ms por merge, pero recorre la tabla entera. Si
  contar se acelera mucho, pasa a importar.
- **Aquí el costo fijo de la GPU no importa.** Un merge le cuesta a la CPU entre 27 y 34 ms, y
  lanzar un kernel cuesta 8,5 µs (entrada 1): miles de veces menos. Es el caso contrario al del
  paso de decode.

Un límite de la medición: el reparto por paso sale de una sola corrida, y en esa ejecución del
benchmark las medianas fueron entre 1 y 5 % más altas que las de la tabla.

### Siguiente

- Las versiones con hilos y en GPU, que tienen que aprender exactamente estos merges.
- Medir cada paso por separado y a varios tamaños, que es donde se ve desde cuándo conviene la
  GPU.
- Probar una tabla de conteo del tamaño del vocabulario que hay en cada merge, para ver si
  explica el 5 % de más.
- El punto de comparación con `tokenizers` de Hugging Face, cuando entre el código de referencia.
- Repetir en Colab.

## 3. A qué velocidad se codifica y se decodifica en un hilo de CPU

- **Fecha:** 2026-12-09
- **Benchmark:** `bpe_encode_bench`
- **Máquina:** `rtx3060ti`
- **Datos:** [`results/rtx3060ti/bpe_encode.csv`](../results/rtx3060ti/bpe_encode.csv)
- **Figura:** [`bpe_encode.png`](../results/rtx3060ti/bpe_encode.png)

### Pregunta

¿A qué velocidad codifica y decodifica el tokenizador con un solo hilo, desde un prompt de 256
bytes hasta el corpus entero?

Importa por dos lados. El corpus entero se codifica una vez para entrenar el modelo, y cada
prompt que llega al servidor se codifica antes de poder atenderlo.

### Qué esperaba

Escrito antes de medir sobre el corpus:

- Codificar aplica los 768 merges en orden, una pasada por merge, y cada pasada cuesta entre 1 y
  2 ns por token. Para el corpus entero, de 7 a 20 s: entre 1,1 y 3 MB/s.
- La velocidad de codificar casi no depende del tamaño, porque un texto corto recibe las mismas
  768 pasadas: entre 1,5 y 4 MB/s para un prompt, a lo sumo el doble que para el corpus. Un prompt
  de 256 bytes debería costar entre 0,06 y 0,2 ms.
- Decodificar es copiar los bytes de cada token: entre 100 y 400 MB/s, al menos 50 veces más
  rápido que codificar.
- Desde unos 4 KB, los bytes por token de un trozo del corpus se parecen a los del corpus entero,
  con menos de 10 % de diferencia.

### Qué se compara

Dos variantes sobre el mismo texto, `encode_cpu_seq` y `decode_cpu_seq`, con los 768 merges
aprendidos del corpus entero. El texto es el comienzo del corpus, de 256 bytes en adelante de a
cuatro veces, y al final el corpus entero.

Codificar aplica los merges en el orden en que se aprendieron, una pasada sobre el texto por
merge. Decodificar concatena los bytes de cada token.

Fijo en todas: `-O3` sin `-march=native`.

### Cómo se midió

Mediana de 10 corridas tras 1 de calentamiento. Los casos de menos de 2 ms se repiten dentro de
cada corrida hasta durar eso. Reloj: `std::chrono::steady_clock`. En cada tamaño se comprueba, en
la misma corrida, que decodificar lo codificado devuelve el texto idéntico.

```
./build/bpe_encode_bench --runs 10 --warmup 1 --csv results/rtx3060ti/bpe_encode.csv
```

### Resultado

1 MB son 1 000 000 de bytes.

| Bytes | Tokens | Bytes por token | Codificar | MB/s | Decodificar | MB/s |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 79 | 3,24 | 66,4 µs | 3,85 | 0,66 µs | 391 |
| 1 024 | 265 | 3,86 | 221 µs | 4,63 | 1,88 µs | 544 |
| 4 096 | 1 178 | 3,48 | 1,00 ms | 4,08 | 8,16 µs | 502 |
| 16 384 | 4 991 | 3,28 | 4,46 ms | 3,67 | 43,3 µs | 379 |
| 65 536 | 19 300 | 3,40 | 16,7 ms | 3,91 | 183 µs | 358 |
| 262 144 | 77 206 | 3,40 | 69,8 ms | 3,76 | 761 µs | 344 |
| 1 048 576 | 308 373 | 3,40 | 270 ms | 3,88 | 3,18 ms | 330 |
| 4 194 304 | 1 234 769 | 3,40 | 1,02 s | 4,10 | 12,7 ms | 331 |
| 16 777 216 | 4 930 237 | 3,40 | 4,17 s | 4,02 | 51,2 ms | 328 |
| 22 104 748, el corpus entero | 6 502 281 | 3,40 | 5,46 s | 4,05 | 64,9 ms | 341 |

Dispersión: al codificar, el rango entre cuartiles es del 14 al 17 % de la mediana hasta 4 KB,
del 7 al 9 % en 16 y 64 KB, y de 3,4 % o menos desde 256 KB. Al decodificar queda entre 2 y 8 %.
Frente a una corrida completa anterior, las medianas cambiaron 2 % en la fila típica; el cambio
mayor fue de 12 %, al codificar 16 KB.

![Tiempo de codificar y de decodificar un texto, de 256 bytes al corpus entero](../results/rtx3060ti/bpe_encode.png)

Los dos ejes son logarítmicos y las dos líneas son rectas: el tiempo es proporcional al tamaño
del texto en todo el rango.

### Conclusión

| Esperaba | Medí |
|---|---|
| El corpus entero en 7 a 20 s, entre 1,1 y 3 MB/s | 5,46 s y 4,05 MB/s: más rápido que el rango |
| Entre 1 y 2 ns por token en cada pasada | 0,79 ns |
| Un prompt de 256 bytes en 0,06 a 0,2 ms | 0,066 ms |
| Casi la misma velocidad en todos los tamaños, a lo sumo el doble | De 3,67 a 4,63 MB/s: 1,26 veces |
| Decodificar entre 100 y 400 MB/s | Entre 328 y 544 MB/s |
| Decodificar al menos 50 veces más rápido que codificar | 84 veces en el corpus entero |
| Desde 4 KB, bytes por token a menos de 10 % del corpus | 2,3 % en 4 KB, 3,4 % en 16 KB, igual desde 64 KB |

Me equivoqué en el costo de cada pasada: 0,79 ns por token y no entre 1 y 2. El número sale de
dividir los 5,46 s entre los 6,96 × 10⁹ tokens recorridos, que son los mismos del entrenamiento
porque codificar el corpus repite sus 768 reemplazos. Coincide con lo que la entrada 2 midió por
otro camino para el paso de reemplazar: 0,77 ns.

Lo que no había previsto:

- **Decodificar se vuelve más lento con el tamaño:** más de 500 MB/s en 1 y 4 KB, y unos 330 MB/s
  desde 1 MB, que son 10 ns por token. No busqué la causa.
- **Los tiempos de codificar textos chicos se dispersan mucho,** hasta 17 %, cuando cada corrida
  dura apenas 2 ms.

Qué significa para el motor:

- **Codificar un prompt es barato.** Un prompt de 256 bytes cuesta 66 µs, y uno que llene el
  contexto de 256 tokens, unos 870 bytes, cerca de 0,2 ms. Hasta que se mida el motor no se sabe
  cuánto pesa eso frente a atender la petición; por ahora se mantiene la decisión de codificar
  los prompts en la CPU.
- **Hay margen si hiciera falta.** Un texto corto recibe las 768 pasadas aunque casi ninguna
  encuentre su par. No lo optimicé porque todavía nada dice que importe.
- **Decodificar no es un problema** en ningún tamaño: 10 ns por token.
- **El corpus se puede codificar por partes.** Como el fin de texto nunca se fusiona, codificar
  cada cuento por separado da los mismos tokens que codificar todo junto: es lo que permite
  repartir el trabajo entre hilos sin cambiar el resultado.

### Siguiente

- Codificar el corpus con varios hilos y en GPU.
- Una vista de velocidad (MB/s) en `bench/plot.py`: en esta figura las dos líneas son rectas y la
  diferencia entre tamaños solo se ve en la tabla.
- El punto de comparación con `tokenizers` de Hugging Face.
- Repetir en Colab.

## 4. Qué aprende el modelo con el presupuesto de entrenamiento por defecto

- **Fecha:** 2026-12-11 (lo que esperaba quedó escrito el 2026-12-10)
- **Script:** `bench/training_bench.sh`
- **Máquina:** `rtx3060ti`
- **Datos:** [`results/rtx3060ti/training/`](../results/rtx3060ti/training): el resumen en
  `summary.csv` y la curva de cada entrenamiento en su CSV
- **Figuras:** [`long_s1337.png`](../results/rtx3060ti/training/long_s1337.png) y
  [`mid_s1337.png`](../results/rtx3060ti/training/mid_s1337.png)
- **Modelo:** [`models/tinystories/`](../models/tinystories)

### Pregunta

¿Hasta dónde llega el modelo con el presupuesto por defecto del entrenamiento de referencia, y
cuánto tarda? ¿Entrenar más pasos lo mejora o solo memoriza el archivo de entrenamiento?

De aquí sale el modelo que el motor va a ejecutar. El motor se prueba contra PyTorch con
cualquier peso, pero la demo y las muestras de texto necesitan un modelo que escriba algo
legible.

### Qué esperaba

Escrito antes de entrenar:

- **Tiempo.** Un paso son 8192 tokens (32 secuencias de 256). Contando el forward y el backward
  estimo 0,28 TFLOP por paso. Con matrices tan chicas la GPU no llega a su pico, así que espero
  de 40 a 80 ms por paso: entre 100 000 y 200 000 tokens por segundo, y de 2 a 5 minutos para
  los 3000 pasos.
- **Pérdida.** Empieza en 6,93 nats por token, que es ln 1024: el modelo sin entrenar reparte la
  probabilidad por igual. Con el presupuesto por defecto espero una pérdida de validación entre
  1,8 y 2,3, y casi igual a la de entrenamiento (menos de 0,05 de diferencia), porque cada token
  se ve solo unas 4 veces.
- **Semillas.** Dos entrenamientos iguales con distinta semilla deberían terminar a menos de
  0,02 uno del otro.
- **Cuatro veces más pasos.** Espero que la validación baje entre 0,15 y 0,3 más, y que la de
  entrenamiento se separe de ella entre 0,1 y 0,2: el modelo tiene 5,08 millones de parámetros y
  vería 17 veces un archivo de 5,85 millones de tokens.
- **FP16 con `--amp`.** Entre 1,2 y 1,8 veces más rápido en esta GPU, con la misma pérdida dentro
  de la variación entre semillas.
- **Muestras.** Con una pérdida cerca de 2 espero frases en inglés bien formadas y con el tono
  de los cuentos, que pierden el hilo o se repiten al cabo de unas oraciones.

### Qué se compara

Seis entrenamientos de la configuración inicial del enunciado (`d_model` 256, 6 capas, 4
cabezas, contexto 256, 5,08 millones de parámetros), todos con `third_party/reference/train.py`
sobre los mismos `data/train.bin` y `data/val.bin`:

| Variante | Pasos | Semilla | Precisión | Para qué |
|---|---:|---:|---|---|
| `base_s1337` | 3000 | 1337 | FP32 | El presupuesto por defecto |
| `base_s1` | 3000 | 1 | FP32 | Cuánto cambia el resultado con la semilla |
| `base_s2` | 3000 | 2 | FP32 | Ídem |
| `mid_s1337` | 6000 | 1337 | FP32 | Agregado después: ver abajo |
| `long_s1337` | 12 000 | 1337 | FP32 | Si entrenar más pasos ayuda |
| `amp_s1337` | 3000 | 1337 | FP16 con `--amp` | Si la precisión mixta acelera sin cambiar la pérdida |

Fijo en todas: lote de 32 secuencias, tasa de aprendizaje de 10⁻³ con calentamiento de 100
pasos y caída en coseno hasta 10⁻⁴, AdamW con decaimiento 0,1.

Regla para elegir el modelo, fijada antes de entrenar: el de menor pérdida sobre el archivo de
validación entero; si la diferencia con el presupuesto por defecto es menor que la variación
entre semillas, se queda el por defecto.

`mid_s1337` no estaba en el plan. Lo agregué después de ver los otros cinco: en `long_s1337` la
validación toca fondo cerca del paso 7000 y después empeora, así que el mejor presupuesto tenía
que estar entre 3000 y 12 000 pasos.

### Cómo se midió

Los cinco entrenamientos del plan corrieron uno tras otro, con la GPU sin otra carga, dentro
del contenedor de desarrollo; `mid_s1337` corrió un minuto después de que terminaran. Cada uno
es una sola corrida: aquí no hay mediana de 10, y lo que varía entre corridas iguales es lo que
muestran las tres semillas.

- **Tiempo:** el que anota `train.py` al terminar. Incluye una evaluación cada 250 pasos y
  guardar el checkpoint en cada una.
- **Pérdida durante el entrenamiento:** la que anota `train.py` en cada evaluación. La de
  entrenamiento es la media de los 250 pasos anteriores. La de validación sale de una muestra de
  20 lotes, la misma en todas las evaluaciones de un entrenamiento pero distinta con cada
  semilla.
- **Pérdida final:** como esa muestra cambia con la semilla, `bench/training_summary.py` mide
  el último checkpoint de cada entrenamiento sobre los dos archivos enteros, en ventanas de 256
  tokens que no se solapan: 22 859 de entrenamiento y 2539 de validación. Siempre en FP32.
  Repetida sobre los mismos checkpoints dio los mismos cuatro decimales.

```
./bench/training_bench.sh rtx3060ti
./tools/export_model.sh runs/mid_s1337 tinystories
./bench/figures.sh
```

### Resultado

Pérdida en nats por token, sobre los archivos enteros:

| Variante | Pasos | Tiempo | ms por paso | Tokens por segundo | Entrenamiento | Validación | Diferencia |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base_s1337` | 3000 | 196,9 s | 65,6 | 124 815 | 1,759 | 1,942 | 0,183 |
| `base_s1` | 3000 | 207,5 s | 69,2 | 118 439 | 1,760 | 1,948 | 0,188 |
| `base_s2` | 3000 | 208,0 s | 69,3 | 118 154 | 1,756 | 1,940 | 0,184 |
| `mid_s1337` | 6000 | 413,9 s | 69,0 | 118 753 | 1,478 | **1,843** | 0,365 |
| `long_s1337` | 12 000 | 837,6 s | 69,8 | 117 364 | 1,223 | 1,902 | 0,679 |
| `amp_s1337` | 3000 | 107,2 s | 35,7 | 229 254 | 1,759 | 1,942 | 0,183 |

- **Semillas:** las tres validaciones del presupuesto por defecto caben en 0,009 (de 1,940 a
  1,948).
- **Más pasos:** con 6000 la validación baja 0,100 respecto del por defecto; con 12 000, solo
  0,041, porque ya viene de vuelta.
- **FP16:** 1,84 veces más rápido, con la validación a 0,0003 de la de FP32.

En `long_s1337` la validación que anota `train.py` baja hasta 1,860 en el paso 6750 y desde ahí
sube hasta 1,909 en el 12 000, mientras la de entrenamiento sigue bajando:

![Pérdida de entrenamiento y de validación con 12 000 pasos: la de validación toca fondo cerca del paso 7000 y vuelve a subir](../results/rtx3060ti/training/long_s1337.png)

El modelo elegido por la regla es `mid_s1337`: tiene la menor pérdida de validación, y su
ventaja de 0,100 sobre el presupuesto por defecto es más de diez veces la variación entre
semillas.

![Pérdida de entrenamiento y de validación del modelo elegido, entrenado con 6000 pasos](../results/rtx3060ti/training/mid_s1337.png)

| | `base_s1337` | `mid_s1337` |
|---|---:|---:|
| Pérdida de validación, nats por token | 1,942 | 1,843 |
| Perplejidad | 6,98 | 6,31 |
| Bits por byte de texto | 0,827 | 0,785 |

Lo que genera `mid_s1337` a partir de tres prompts cortados del archivo de validación,
eligiendo siempre el token más probable (`\0` es el byte de fin de texto):

| Prompt | Lo que sigue |
|---|---|
| `whole family.\n` | `One day, a little girl named Lily came to the family. She saw the family with pretty pictures. She wanted to make them happy. She said, "Let's make a big picture with the family!" So, they made a big p` |
| `cat, Fluffy, came into the kitchen. Fluffy was very curious and wanted to see what Nana was doing. F` | `luffy tried to open the cage and see what was inside.\nFluffy tried to open the cage and see what was inside. She opened the cage and found a big box. Fluffy opened the box and found a big ball` |
| `[...] Today, Tim spun around near the desk. He felt very dizzy and bumped into the desk. The des` | `k was big and strong. Tim was happy that he could help his mom and dad. They knew that they would always be best friends.\0Once upon a time, there was a little girl named Lily. She loved to play with her toys and eat yummy food. One day, she found a big ` |

### Conclusión

| Qué | Esperaba | Medí |
|---|---|---|
| Tiempo de 3000 pasos | 2 a 5 min | 3,3 a 3,5 min |
| Tiempo por paso | 40 a 80 ms | 66 a 69 ms |
| Tokens por segundo | 100 000 a 200 000 | 118 000 a 125 000 |
| Validación con 3000 pasos | 1,8 a 2,3 | 1,94 |
| Diferencia entre validación y entrenamiento con 3000 pasos | menos de 0,05 | 0,18 |
| Variación entre semillas | menos de 0,02 | 0,009 |
| Validación con 12 000 pasos frente a 3000 | 0,15 a 0,3 más baja | 0,04 más baja |
| Diferencia entre validación y entrenamiento con 12 000 pasos | 0,1 a 0,2 | 0,68 |
| FP16 frente a FP32 | 1,2 a 1,8 veces más rápido, misma pérdida | 1,84 veces, misma pérdida |

Lo que acerté: el tiempo, la pérdida del presupuesto por defecto, la variación entre semillas y
que FP16 no cambia el resultado.

En lo que me equivoqué:

- **El modelo memoriza mucho antes de lo que supuse.** Con el presupuesto por defecto ya hay
  0,18 de diferencia entre validación y entrenamiento, y con 12 000 pasos, 0,68. Razoné que ver
  cada token 4 veces era poco; no pesé que el modelo tiene casi un parámetro por token de
  entrenamiento (5,08 millones frente a 5,85). Esa es mi explicación; no la verifiqué con un
  corpus más grande.
- **Entrenar cuatro veces más no es cuatro veces mejor, ni siquiera mejor que el doble.** Desde
  el paso 7000 la validación empeora: lo que el modelo aprende de ahí en adelante es el archivo
  de entrenamiento, no el idioma.

Qué significa para el proyecto:

- **El modelo que ejecuta el motor es `mid_s1337`,** 6000 pasos y 6,9 minutos de
  entrenamiento. Sus pesos y sus salidas de referencia están en `models/tinystories/`.
- **El corpus es chico para este modelo.** El límite no está en los pasos sino en los 22 MB de
  texto: con el mismo modelo, bajar más la validación pide más cuentos, no más entrenamiento.
  Es lo que sugieren las curvas; no lo probé con más texto.
- **El byte de fin de texto funciona.** En la tercera muestra el modelo cierra el cuento, emite
  el byte 0 y empieza otro con "Once upon a time". El servidor puede usar ese byte para saber
  que una respuesta terminó.
- **Las muestras se leen como los cuentos del corpus,** con frases bien formadas, y se repiten
  o pierden el hilo, como esperaba. Elegir siempre el token más probable favorece la repetición
  (segunda muestra); con temperatura y top-p debería bajar, y se verá cuando exista el sampling.
- **`--amp` conviene para experimentar:** la mitad del tiempo y la misma pérdida. El modelo
  elegido quedó entrenado en FP32, como los demás de la comparación.

Límites de esta medición:

- Cada entrenamiento es una sola corrida. El primero fue 5 % más rápido que los otros de FP32;
  la GPU empezó a 38 °C y terminó a 87 °C, pero no comprobé que esa sea la causa.
- El modelo se eligió con el mismo archivo con que se mide su validación, así que 1,843 es algo
  optimista. No hay un tercer archivo apartado para confirmarlo.
- `train.py` guarda solo el último checkpoint: del mejor punto de `long_s1337`, cerca del paso
  6750, no quedó el modelo.
- `mid_s1337` salió de mirar los otros resultados y no de una búsqueda. En su último tramo la
  validación todavía bajaba 0,003 cada 500 pasos, así que un presupuesto entre 6000 y 8000
  pasos podría dar algo mejor. No lo probé: la ganancia esperable es menor que 0,02.

### Siguiente

- El motor en un hilo de CPU, que tiene que reproducir `models/tinystories/reference.json`: los
  logits de la última posición y los tokens generados.
- Muestras con temperatura y top-p, cuando exista el sampling.
- Repetir el entrenamiento en Colab, con `--amp`, para comparar el tiempo con la T4.
- El punto de comparación con `tokenizers` de Hugging Face, todavía pendiente.

## 5. Cuánto se aparta el motor de CPU de PyTorch

- **Fecha:** 2026-12-11
- **Prueba:** `reference_test`
- **Máquinas:** `rtx3060ti` (su CPU) y `mac`
- **Datos:** [`models/tinystories/reference.json`](../models/tinystories/reference.json) y los
  modelos mínimos de [`tests/fixtures/`](../tests/fixtures)

### Pregunta

¿El motor en un hilo de CPU da los mismos logits y genera los mismos tokens que PyTorch con el
modelo entrenado? ¿De qué tamaño es la diferencia?

Es la prueba principal de que el motor está bien. Todo lo que venga después, con hilos o en
GPU, se compara contra esta versión, así que primero tiene que quedar claro cuánto se aparta
ella de la referencia.

### Qué esperaba

Escrito antes de comparar por primera vez:

- **Logits.** El motor hace las mismas operaciones que PyTorch en FP32, pero suma en otro orden,
  y cada suma redondea distinto. Espero un error absoluto máximo entre 10⁻⁵ y 2 · 10⁻⁴ en logits
  que llegan a 19: un error relativo entre 5 · 10⁻⁷ y 10⁻⁵.
- **Con el largo del prompt.** Algo más de error en los prompts largos, porque la atención suma
  más términos, pero del mismo orden.
- **Tokens generados.** Los mismos 50 tokens en los cuatro prompts que dejan lugar, y el único
  token del prompt que llena el contexto. Un cambio de token pediría que los dos logits más
  altos estuvieran a menos de 10⁻⁴ uno del otro en alguno de los 201 pasos.
- **Entre máquinas.** Errores distintos en la Mac y en la PC, porque el compilador de la Mac
  funde cada multiplicación con su suma en una sola instrucción y el de la PC no, pero del
  mismo orden.

### Qué se compara

El motor de CPU (`src/engine/`) contra las salidas que `export.py` calculó con PyTorch 2.5.1 en
CPU y FP32, para cuatro modelos:

| Modelo | `d_model` | Capas | Cabezas | Contexto | Filtro | Ventana | Pesos |
|---|---:|---:|---:|---:|---:|---|---|
| `models/tinystories` | 256 | 6 | 4 | 256 | 4 | sin ventana | Entrenados |
| `tests/fixtures/window` | 32 | 2 | 4 | 24 | 4 | 6 | Al azar |
| `tests/fixtures/narrow` | 24 | 3 | 3 | 16 | 2 | sin ventana | Al azar |
| `tests/fixtures/wide_conv` | 16 | 1 | 2 | 20 | 6 | 10 | Al azar |

Los tres modelos mínimos están porque el entrenado no usa la ventana deslizante ni otros tamaños
de cabeza o de filtro. Los genera `tests/fixtures/make_fixtures.sh` con el código de referencia.

### Cómo se midió

Para cada prompt de cada `reference.json`:

- **Logits.** El forward completo del motor sobre el prompt, y de ahí los logits de la última
  posición contra los de PyTorch. El error absoluto es la mayor diferencia entre los
  `vocab_size` logits; el relativo, esa diferencia dividida por el mayor logit en valor absoluto.
- **Tokens.** El motor continúa el prompt con prefill y un paso de decode por token, usando el
  KV cache y eligiendo siempre el token más probable, y se comparan los tokens uno por uno.

En la PC, compilado con g++ 10.5 y `-O3`; en la Mac, con Apple clang 21 y `-O3`. Sin
`-ffast-math` en ninguna: las sumas se hacen en el orden en que están escritas.

```
./build/reference_test
```

### Resultado

El modelo entrenado, en las dos máquinas:

| Prompt, tokens | Mayor logit | Error absoluto, PC | Error absoluto, Mac | Error relativo, PC | Error relativo, Mac | Tokens iguales |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 8,43 | 7,2 · 10⁻⁶ | 5,7 · 10⁻⁶ | 8,5 · 10⁻⁷ | 6,8 · 10⁻⁷ | 50 de 50 |
| 8 | 11,58 | 7,6 · 10⁻⁶ | 7,6 · 10⁻⁶ | 6,6 · 10⁻⁷ | 6,6 · 10⁻⁷ | 50 de 50 |
| 32 | 15,01 | 1,3 · 10⁻⁵ | 9,5 · 10⁻⁶ | 8,9 · 10⁻⁷ | 6,4 · 10⁻⁷ | 50 de 50 |
| 128 | 16,81 | 8,1 · 10⁻⁶ | 1,4 · 10⁻⁵ | 4,8 · 10⁻⁷ | 8,2 · 10⁻⁷ | 50 de 50 |
| 256 | 18,97 | 1,1 · 10⁻⁵ | 1,1 · 10⁻⁵ | 5,5 · 10⁻⁷ | 6,0 · 10⁻⁷ | 1 de 1 |

Los modelos mínimos, cuyos logits son de décimas. El peor de sus cuatro prompts:

| Modelo | Error absoluto, PC | Error absoluto, Mac | Error relativo, PC | Error relativo, Mac | Tokens iguales |
|---|---:|---:|---:|---:|---|
| `window` | 6,0 · 10⁻⁸ | 6,0 · 10⁻⁸ | 2,2 · 10⁻⁷ | 2,4 · 10⁻⁷ | 58 de 58 |
| `narrow` | 4,5 · 10⁻⁸ | 5,2 · 10⁻⁸ | 1,9 · 10⁻⁷ | 2,3 · 10⁻⁷ | 40 de 40 |
| `wide_conv` | 4,2 · 10⁻⁸ | 4,5 · 10⁻⁸ | 2,0 · 10⁻⁷ | 2,2 · 10⁻⁷ | 52 de 52 |

En total, los 351 tokens generados son los de PyTorch en las dos máquinas.

### Conclusión

| Qué | Esperaba | Medí |
|---|---|---|
| Error absoluto en el modelo entrenado | 10⁻⁵ a 2 · 10⁻⁴ | 5,7 · 10⁻⁶ a 1,4 · 10⁻⁵ |
| Error relativo | 5 · 10⁻⁷ a 10⁻⁵ | 4,8 · 10⁻⁷ a 8,9 · 10⁻⁷ |
| Más error en los prompts largos | Sí, del mismo orden | Sin tendencia clara |
| Tokens generados | Todos iguales | Los 351 iguales |
| Entre máquinas | Distinto, del mismo orden | Distinto, del mismo orden |

- **El motor reproduce a PyTorch.** El error quedó en el borde bajo de lo que esperaba, y en
  varios prompts por debajo: menos de 10⁻⁶ relativo, que son unas pocas unidades del último
  dígito de un `float`.
- **El largo del prompt no lo empeora de forma clara.** En la Mac el peor es el prompt de 128
  tokens y en la PC el de 32. Esperaba verlo crecer con el largo y no se ve.
- **La ventana deslizante también coincide,** en dos tamaños (6 y 10) y con prompts más largos
  que la ventana.
- **Los límites de la prueba:** 10⁻⁴ de error absoluto y 10⁻⁵ de error relativo. El enunciado
  propone alrededor de 10⁻³; exijo diez veces menos porque el motor hace las mismas operaciones
  y solo cambia el orden de las sumas, y lo medido queda siete veces por debajo de ese límite.
  El relativo es el que vale para los modelos con pesos al azar.

Antes de dar por buena la prueba introduje 24 errores a propósito en el motor, uno por vez: la
GELU aproximada, la varianza no sesgada, el filtro de la convolución al revés, una clave de más
en la ventana, claves y valores intercambiados y otros. Las pruebas detectaron los 24. Uno, usar
en el tercer LayerNorm los pesos del segundo, solo lo ve la comparación con PyTorch: ninguna
prueba unitaria puede saber cómo se conectan las capas. Y los dos errores de la ventana solo los
veían las pruebas unitarias hasta que agregué los modelos mínimos.

Límites:

- Son 5 prompts del modelo entrenado y 12 de los mínimos. Un error que solo aparezca con otros
  datos no se vería.
- La referencia se calculó en una sola máquina, la PC. No comprobé cuánto cambian las salidas
  de PyTorch entre máquinas o versiones.
- El motor procesa una secuencia por vez. El lote, donde cada petición va por su propia
  posición, llega con el servidor.

### Siguiente

- Medir el motor: el prefill según el largo del prompt y el decode con y sin KV cache.
- La versión con varios hilos y los kernels de GPU, que se comparan contra esta.
- Los modelos grandes con pesos al azar que pide el enunciado, para medir.
