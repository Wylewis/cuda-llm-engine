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

## 6. Cuánto tarda el motor de CPU en un hilo: prefill y decode

- **Fecha:** 2026-12-11
- **Benchmarks:** `prefill_bench` y `decode_bench`
- **Máquina:** `rtx3060ti`, solo su CPU
- **Datos:** [`prefill.csv`](../results/rtx3060ti/prefill.csv) y
  [`decode.csv`](../results/rtx3060ti/decode.csv)
- **Figuras:** [`prefill.png`](../results/rtx3060ti/prefill.png),
  [`decode.png`](../results/rtx3060ti/decode.png),
  [`decode_speedup.png`](../results/rtx3060ti/decode_speedup.png) y
  [`decode_cache.png`](../results/rtx3060ti/decode_cache.png)

### Pregunta

Con el modelo entrenado y un solo hilo de CPU: ¿cuánto tarda el prefill según el largo del
prompt? ¿Cuánto cuesta generar un token según lo que ya hay en el contexto, con el KV cache y
sin él? ¿Y con una ventana deslizante?

Es la línea base del motor. La versión con hilos, los kernels de GPU y PyTorch se miden contra
estos tiempos.

### Qué esperaba

Escrito antes de medir. Lo único que ya había visto es lo que imprimió `generate` al probarlo
en la PC: 3,7 ms por token, con contextos de 2 a 62 tokens.

- **Decode con KV cache.** Casi todo el trabajo son los productos contra las matrices de pesos,
  que no dependen del contexto: unos 9,9 millones de operaciones por token. La atención sí crece
  con el contexto, y con 255 tokens suma otro 16 %. Espero de 3,5 a 3,8 ms con el contexto
  corto y de 4,0 a 4,5 ms con 255 tokens.
- **Decode sin KV cache.** Recalcular toda la secuencia cuesta lo que un prefill de ese largo:
  cerca de 1 s con 255 tokens de contexto. El KV cache lo haría entre 220 y 260 veces más
  rápido ahí, y solo 2 veces con un token de contexto.
- **Prefill.** Por token, algo menos que un paso de decode, porque los logits se calculan solo
  para la última posición: de 3,3 a 3,6 ms por token. En total, de 105 a 115 ms para 32
  tokens, de 430 a 470 ms para 128 y de 0,87 a 0,97 s para 256, donde la atención ya pesa un
  8 %.
- **Ventana de 64.** Igual que sin ventana hasta 63 tokens de contexto. Con 255, un 10 % más
  rápido, porque la atención mira 64 claves en vez de 256.
- **Dispersión.** Menos de 2 % entre cuartiles: son operaciones de milisegundos en un hilo.

### Qué se compara

Con el modelo entrenado y tokens cualesquiera del vocabulario, porque el tiempo no depende de
cuáles sean:

| Variante | Benchmark | Qué hace |
|---|---|---|
| `cpu_seq` | `prefill_bench` | El prefill de un prompt de 1, 8, 32, 64, 128 y 256 tokens |
| `cpu_seq` | `decode_bench` | Un paso de decode con el KV cache, cuando el contexto ya tiene 1, 8, 32, 64, 128 y 255 tokens |
| `cpu_seq_no_cache` | `decode_bench` | Lo mismo sin KV cache: recalcular la secuencia entera, que es un prefill de un token más |
| `cpu_seq_window64` | `decode_bench` | El paso de decode con KV cache y una ventana de 64 tokens, sobre los mismos pesos |

Fijo en todas: un hilo, `-O3` sin `-march=native`.

### Cómo se midió

Mediana de 20 corridas tras 3 de calentamiento, con `std::chrono::steady_clock`. En la misma
corrida se comprueba que el prefill da los logits del forward completo, que el decode con cache
da exactamente los logits de recalcular la secuencia, y que la ventana no cambia los logits
mientras el contexto entra en ella.

Son dos corridas completas con la máquina en reposo. Antes hubo otra tanda que descarté: había
un juego abierto en la PC y los tiempos subían y bajaban sin orden entre contextos.

```
./build/prefill_bench --csv results/rtx3060ti/prefill.csv
./build/decode_bench --csv results/rtx3060ti/decode.csv
```

### Resultado

El prefill:

| Tokens del prompt | Mediana | Entre cuartiles | ms por token | Tokens por segundo |
|---:|---:|---:|---:|---:|
| 1 | 3,61 ms | 3,60 a 3,66 ms | 3,61 | 277 |
| 8 | 27,85 ms | 27,79 a 27,87 ms | 3,48 | 287 |
| 32 | 111,80 ms | 111,19 a 111,91 ms | 3,49 | 286 |
| 64 | 224,19 ms | 222,81 a 224,71 ms | 3,50 | 285 |
| 128 | 452,44 ms | 450,26 a 454,16 ms | 3,53 | 283 |
| 256 | 920,06 ms | 916,12 a 922,92 ms | 3,59 | 278 |

![Tiempo del prefill según el largo del prompt, en un hilo de CPU](../results/rtx3060ti/prefill.png)

Generar un token, según cuántos hay ya en el contexto:

| Contexto, tokens | Con KV cache | Sin KV cache | Veces más rápido con cache | Con cache y ventana de 64 | La ventana, frente a no tenerla |
|---:|---:|---:|---:|---:|---:|
| 1 | 3,54 ms | 6,77 ms | 1,9 | 3,49 ms | −1,4 % |
| 8 | 3,56 ms | 30,41 ms | 8,6 | 3,56 ms | +0,2 % |
| 32 | 3,61 ms | 111,5 ms | 30,9 | 3,58 ms | −0,9 % |
| 64 | 3,64 ms | 221,0 ms | 60,7 | 3,60 ms | −1,0 % |
| 128 | 3,73 ms | 442,9 ms | 118,8 | 3,61 ms | −3,1 % |
| 255 | 3,93 ms | 894,6 ms | 227,8 | 3,64 ms | −7,4 % |

![Tiempo de generar un token según el contexto, con y sin KV cache](../results/rtx3060ti/decode.png)

![Cuántas veces más rápido es generar un token con el KV cache](../results/rtx3060ti/decode_speedup.png)

En esas figuras la línea con cache y la de la ventana se confunden. Solas y con el eje desde
cero:

![Tiempo de un paso de decode con KV cache, con y sin ventana de 64 tokens](../results/rtx3060ti/decode_cache.png)

Dispersión: el rango entre cuartiles va de 0,3 a 1,6 % de la mediana en el prefill y de 0,4 a
2,7 % en el decode. Entre las dos corridas el decode cambió 0,5 % en la fila típica y 2,1 % en
la peor. El prefill, en cambio, salió entre 3,1 y 4,8 % más lento en la segunda corrida, en
todos los tamaños por igual.

### Conclusión

| Qué | Esperaba | Medí |
|---|---|---|
| Decode con cache, contexto corto | 3,5 a 3,8 ms | 3,54 ms |
| Decode con cache, 255 tokens de contexto | 4,0 a 4,5 ms | 3,93 ms |
| Lo que agrega la atención con 255 tokens | 16 % | 11 % |
| Decode sin cache, 255 tokens de contexto | cerca de 1 s | 0,89 s |
| Lo que acelera el KV cache con 255 tokens | 220 a 260 veces | 228 veces |
| Lo que acelera con 1 token | 2 veces | 1,9 veces |
| Prefill, por token | 3,3 a 3,6 ms | 3,48 a 3,61 ms |
| Prefill de 32, 128 y 256 tokens | 105 a 115 ms, 430 a 470 ms, 0,87 a 0,97 s | 112 ms, 452 ms, 0,92 s |
| Ventana de 64, con 255 tokens | 10 % más rápido | 7,4 % más rápido |
| Dispersión | menos de 2 % | de 0,3 a 2,7 % |

Los tiempos absolutos coinciden, pero eso prueba poco: ya había visto 3,7 ms por token antes
de escribir lo que esperaba. Lo que sí se podía fallar es la forma, y ahí:

- **El KV cache es lo que hace posible el decode.** Con cache, generar un token cuesta casi lo
  mismo con 1 token de contexto que con 255: de 3,54 a 3,93 ms. Sin cache, el costo crece con
  el contexto y llega a 0,89 s por token.
- **La atención pesa menos de lo que calculé.** Con 255 tokens de contexto agrega 11 % y no
  16 %, y por eso la ventana de 64 ahorra 7,4 % y no 10 %. Conté sus operaciones como si
  corrieran a la misma velocidad que las de las capas lineales; la entrada 7 muestra que van
  al doble.
- **El prefill no tiene economía de escala en un hilo.** Procesar 256 tokens de una vez cuesta
  por token lo mismo que procesarlos de a uno: 3,5 a 3,6 ms.

Qué significa para el proyecto:

- **La línea base queda en 3,5 a 3,9 ms por token generado** y 0,92 s hasta el primer token con
  un prompt de 256 tokens. Contra estos números se miden los hilos, la GPU y PyTorch.
- **El prefill es donde más hay para ganar.** Un prompt que llena el contexto tarda casi un
  segundo antes de dar el primer token, y es trabajo que se puede repartir: 256 posiciones que
  pasan por las mismas matrices.
- **La ventana importa poco con este modelo.** Con 256 tokens de contexto como mucho, la
  atención es una parte chica del paso. Importará con los contextos de 2048 de los modelos
  grandes.

Límites:

- Las medianas del prefill cambiaron entre 3 y 5 % de una corrida a la otra, todas en el mismo
  sentido, mientras que dentro de cada corrida el rango entre cuartiles es menor que 1 %. No
  encontré la causa; supongo que es la frecuencia del procesador, que cambia con la
  temperatura. Una diferencia menor que 5 % entre dos versiones no se puede dar por cierta con
  una sola corrida.
- Es una sola secuencia. Con varias a la vez, que es lo que hace el servidor, los números son
  otros.

### Siguiente

- La versión con varios hilos y los kernels de GPU, contra estos tiempos.
- Los mismos benchmarks con los modelos grandes del enunciado, donde el contexto llega a 2048.
- El tiempo de PyTorch en CPU para los mismos casos, con `bench_torch.py`.

## 7. En qué se va el tiempo del motor de CPU, operación por operación

- **Fecha:** 2026-12-11
- **Benchmark:** `kernels_bench`
- **Máquina:** `rtx3060ti`, solo su CPU
- **Datos:** [`results/rtx3060ti/kernels.csv`](../results/rtx3060ti/kernels.csv)
- **Figura:** [`kernels.png`](../results/rtx3060ti/kernels.png)

### Pregunta

¿Cuánto tarda cada operación del motor con los tamaños que usa el modelo, y qué parte del
prefill y del decode se lleva cada una?

Dice qué conviene paralelizar primero, y deja medida cada operación en un hilo, que es contra
lo que se va a comparar su versión con hilos y su kernel de GPU.

### Qué esperaba

Escrito antes de medir:

- **Las capas lineales se llevan casi todo:** entre 80 y 85 % de un paso de decode con 255
  tokens de contexto, y entre 82 y 88 % de un prefill de 256. Dentro de ellas, `fc1` y `fc2`
  un 27 a 29 % del total cada una, `qkv` un 20 a 22 %, `proj` un 7 % y los logits un 4 a 5 %
  en el decode.
- **La atención:** de 8 a 14 % del decode con 255 tokens de contexto y de 6 a 9 % del prefill
  de 256.
- **La GELU pesa más de lo que parece:** son 6144 llamadas a `erf` por token. A 20 o 40 ns
  cada una, de 3 a 7 %.
- **LayerNorm, la convolución, los embeddings y las sumas:** menos de 2 % entre todas.
- **Velocidad de las capas lineales:** entre 2,5 y 3 GFLOP/s. El producto escalar suma sobre un
  solo acumulador y sin `-ffast-math` el compilador no puede repartirlo, así que queda limitado
  por lo que tarda una suma en terminar antes de empezar la siguiente.
- **Con la cantidad de filas:** el tiempo por fila de cada operación, constante dentro de un
  10 %, salvo la atención, que crece con el cuadrado.
- **La suma de las partes:** los tiempos de las operaciones, sumados según cuántas veces las
  llama el modelo, a menos de 5 % del prefill y del decode medidos enteros.

### Qué se compara

Trece operaciones del motor, cada una con 1, 4, 16, 64 y 256 filas (una fila por posición de
la secuencia), sobre los pesos de la primera capa del modelo entrenado y sobre datos que salen
de ellos. En la misma corrida se miden además el modelo entero: un prefill de 256 tokens y un
paso de decode con 255 de contexto.

La atención se mide de dos formas: `attention`, con una consulta por fila desde la posición 0,
que es lo que hace el prefill; y `attention_step`, con una sola consulta sobre tantas claves
como filas, que es lo que hace el decode.

### Cómo se midió

Mediana de 20 corridas tras 3 de calentamiento. Una operación de menos de 2 ms se repite dentro
de cada corrida hasta durar eso. La GELU trabaja en el lugar, así que en cada repetición se le
devuelve su entrada con una copia que queda dentro del tiempo.

El reparto sale de multiplicar la mediana de cada operación por las veces que el modelo la
llama: tres LayerNorm, una convolución, cuatro capas lineales, una atención y una GELU por
capa, y los logits una vez.

```
./build/kernels_bench --csv results/rtx3060ti/kernels.csv
```

### Resultado

Qué parte se lleva cada operación:

| Operación | En un prefill de 256 tokens | Parte | En un paso de decode con 255 de contexto | Parte |
|---|---:|---:|---:|---:|
| `linear_fc2`, de 1024 a 256 | 283,0 ms | 33,6 % | 1,107 ms | 31,1 % |
| `linear_fc1`, de 256 a 1024 | 258,8 ms | 30,7 % | 1,004 ms | 28,2 % |
| `linear_qkv`, de 256 a 768 | 193,3 ms | 22,9 % | 0,753 ms | 21,1 % |
| `linear_proj`, de 256 a 256 | 64,4 ms | 7,6 % | 0,251 ms | 7,0 % |
| Atención | 30,7 ms | 3,6 % | 0,242 ms | 6,8 % |
| Logits, de 256 a 1024 | 0,2 ms | 0,0 % | 0,167 ms | 4,7 % |
| GELU | 10,3 ms | 1,2 % | 0,028 ms | 0,8 % |
| LayerNorm | 1,9 ms | 0,2 % | 0,008 ms | 0,2 % |
| Convolución, sumas, embeddings y guardar claves y valores | 0,7 ms | 0,1 % | 0,003 ms | 0,1 % |
| **Suma** | **843,3 ms** | | **3,562 ms** | |
| El modelo entero, medido | 897,2 ms | | 3,912 ms | |

La suma queda 6,0 % por debajo del prefill medido entero y 8,9 % por debajo del paso de
decode. En la otra corrida, 5,7 % y 10,0 %.

El tiempo por fila de las operaciones que más pesan, en microsegundos:

| Operación | 1 fila | 4 | 16 | 64 | 256 |
|---|---:|---:|---:|---:|---:|
| `linear_qkv` | 125,5 | 126,4 | 126,6 | 125,8 | 125,8 |
| `linear_proj` | 41,8 | 42,0 | 41,9 | 42,5 | 41,9 |
| `linear_fc1` | 167,3 | 167,5 | 168,1 | 167,9 | 168,5 |
| `linear_fc2` | 184,4 | 184,2 | 184,0 | 184,1 | 184,3 |
| `gelu` | 4,73 | 5,05 | 5,27 | 5,77 | 6,73 |
| `layer_norm` | 0,427 | 0,423 | 0,422 | 0,423 | 0,422 |
| `causal_conv` | 0,273 | 0,274 | 0,270 | 0,269 | 0,272 |
| `attention` | 0,30 | 0,52 | 1,45 | 5,12 | 20,0 |

![Tiempo de cada operación del motor según la cantidad de filas](../results/rtx3060ti/kernels.png)

Las capas lineales corren a 3,1 GFLOP/s con 1 fila y con 256, salvo `linear_fc2`, a 2,85. La
atención de un paso de decode cuesta 39 ns por clave y por cabeza. La GELU, 4,6 ns por valor
con una fila y 6,6 ns con 256.

Dispersión: el rango entre cuartiles es de 0,7 % en la fila típica; la peor, la GELU con 256
filas, llega a 9,2 %. Entre las dos corridas las medianas cambiaron entre 1 y 3,5 %, salvo la
de guardar las claves y los valores de una fila, que son 40 ns y cambió 18 %.

### Conclusión

| Qué | Esperaba | Medí |
|---|---|---|
| Capas lineales, en el decode | 80 a 85 % | 92,1 % |
| Capas lineales, en el prefill | 82 a 88 % | 94,8 % |
| `fc1`, `fc2`, `qkv`, `proj` y logits, en el decode | 27 a 29, 27 a 29, 20 a 22, 7 y 4 a 5 % | 28,2, 31,1, 21,1, 7,0 y 4,7 % |
| Atención, en el decode | 8 a 14 % | 6,8 % |
| Atención, en el prefill | 6 a 9 % | 3,6 % |
| GELU | 3 a 7 % | 0,8 % en el decode y 1,2 % en el prefill |
| LayerNorm, convolución, embeddings y sumas | menos de 2 % | 0,3 % |
| Velocidad de las capas lineales | 2,5 a 3 GFLOP/s | 3,1 GFLOP/s; 2,85 en `fc2` |
| Tiempo por fila constante dentro de 10 % | Sí, salvo la atención | Sí, salvo la atención y la GELU |
| La suma de las partes, frente al modelo entero | a menos de 5 % | 6,0 y 8,9 % menos |

Acerté el reparto entre las capas lineales. En lo demás me equivoqué hacia el mismo lado: todo
lo que no es una capa lineal pesa menos de lo que supuse.

- **`erf` es cinco veces más barata de lo que creía:** 4,6 ns por valor, no entre 20 y 40. La
  GELU no llega al 1 % del decode.
- **La atención hace sus cuentas al doble de velocidad que las capas lineales.** Por clave y
  por cabeza son 256 operaciones en 39 ns: 6,5 GFLOP/s frente a 3,1. No medí por qué; la parte
  que mezcla los valores es una suma de vectores, que el compilador puede vectorizar, y el
  producto escalar de las capas lineales no.
- **El tiempo por fila de la GELU sube 42 % entre 1 y 256 filas.** Con 256 filas son 1 MB de
  entrada y 1 MB de salida, y la copia que le devuelve su entrada va dentro del tiempo.
- **La suma de las partes no llega al modelo entero.** Faltan 6 % en el prefill y 9 % en el
  decode, en las dos corridas. Es la pregunta de la entrada 8.

Qué significa para el proyecto:

- **Hay un solo lugar donde mirar: las capas lineales,** que son más del 92 % del tiempo. Y
  corren a 0,64 ns por peso, unas tres veces el ciclo del procesador. Coincide con la
  explicación que di antes de medir, que cada suma espera a que termine la anterior del mismo
  acumulador, pero no la comprobé cambiando el código. Es la primera optimización a probar en
  la CPU, antes que los hilos.
- **Tener más filas no ayuda.** Cada capa lineal tarda por fila lo mismo con 1 que con 256:
  esta versión no aprovecha que en el prefill la misma matriz se usa 256 veces seguidas.
- **En la GPU, las operaciones chicas van a costar más que en la CPU.** Un LayerNorm de una
  fila tarda 0,43 µs aquí y lanzar un kernel cuesta 8,5 µs (entrada 1). En un paso de decode,
  LayerNorm, la convolución y la GELU son 31 llamadas: lanzadas una por una serían 0,26 ms
  solo de costo fijo, el 7 % de lo que tarda hoy el paso entero en un hilo.

Límites:

- Los datos de cada operación salen de la primera capa. Las otras cinco tienen las mismas
  formas, pero no los mismos valores.
- `linear_fc2` es 9 % más lenta por peso que las otras capas lineales y no busqué la causa.

### Siguiente

- La entrada 8: por qué el modelo entero tarda más que la suma de sus operaciones.
- El producto escalar con varios acumuladores o vectorizado, medido contra este.
- Estas mismas operaciones con varios hilos y como kernels de GPU, en este benchmark.

## 8. Por qué un paso de decode tarda más que la suma de sus operaciones

- **Fecha:** 2026-12-11
- **Benchmark:** `decode_layers_bench`
- **Máquina:** `rtx3060ti`, solo su CPU
- **Datos:** [`results/rtx3060ti/decode_layers.csv`](../results/rtx3060ti/decode_layers.csv)
- **Figura:** [`decode_layers.png`](../results/rtx3060ti/decode_layers.png)

### Pregunta

En la entrada 7 el modelo entero tardó más que sus operaciones medidas una por una: 6 % más en
el prefill y 9 % más en el paso de decode, en las dos corridas. ¿Es la memoria caché?

Importa porque dice si el decode en CPU está limitado solo por el cálculo o también por traer
los pesos desde la memoria, que es lo que el enunciado anticipa para el modelo grande en GPU.

### Qué esperaba

Escrito después de ver esa diferencia y antes de correr este experimento:

- **La explicación que propongo.** Los pesos del modelo son 20 MB y la caché L3 de este
  procesador es de 16 MB. Cuando una operación se mide sola, repite siempre la misma matriz, de
  1 MB como mucho, que queda en la caché. En un paso de decode cada matriz se usa una vez y
  después vienen las otras 24: cuando le vuelve a tocar, ya la desalojaron y hay que traerla
  de la memoria.
- **Cómo se comprueba.** Con modelos de pesos al azar iguales al entrenado salvo en la cantidad
  de capas: 1, 2, 4, 6, 8, 12 y 16, que son de 4,5 a 52 MB de pesos. Si la explicación es
  correcta, el tiempo por capa de un paso de decode no es constante: con 1 y 2 capas, cuyos
  pesos entran en la L3, debería estar cerca de los 0,53 ms que suman las operaciones medidas
  solas; con 6 capas, en los 0,57 ms que ya vi; y con 8 o más, igual o algo más arriba, hasta
  0,60 ms.
- **Si estoy equivocado,** el tiempo por capa sale igual con cualquier cantidad de capas, cerca
  de 0,57 ms, y la diferencia viene de otra cosa.

### Qué se compara

Un paso de decode con 8 tokens de contexto, en siete modelos con pesos al azar iguales al
entrenado salvo en la cantidad de capas: 1, 2, 4, 6, 8, 12 y 16. Sus pesos ocupan de 4,5 a
52 MB; la caché L3 del procesador es de 16 MB por cada grupo de cuatro núcleos.

El tiempo por capa es el del paso menos lo que se hace fuera de las capas (el embedding, el
LayerNorm final y los logits, medidos aparte en la misma corrida: 0,174 ms), dividido por la
cantidad de capas.

### Cómo se midió

Mediana de 20 corridas tras 3 de calentamiento, dos corridas completas con la máquina en
reposo. El contexto corto es para que la atención no cuente: lo que cambia entre un modelo y
otro es solo cuántos pesos hay que recorrer.

```
./build/decode_layers_bench --csv results/rtx3060ti/decode_layers.csv
```

### Resultado

| Capas | Pesos | Un paso de decode | Por capa | Por capa, en la otra corrida |
|---:|---:|---:|---:|---:|
| 1 | 4,5 MB | 0,718 ms | 0,544 ms | 0,546 ms |
| 2 | 7,6 MB | 1,269 ms | 0,548 ms | 0,542 ms |
| 4 | 14,0 MB | 2,386 ms | 0,553 ms | 0,552 ms |
| 6 | 20,3 MB | 3,561 ms | 0,565 ms | 0,565 ms |
| 8 | 26,6 MB | 4,728 ms | 0,569 ms | 0,570 ms |
| 12 | 39,3 MB | 7,008 ms | 0,570 ms | 0,569 ms |
| 16 | 52,0 MB | 9,281 ms | 0,569 ms | 0,571 ms |

![Tiempo por capa de un paso de decode según la cantidad de capas del modelo](../results/rtx3060ti/decode_layers.png)

Las operaciones de una capa medidas solas, sin la atención, suman 0,526 ms (entrada 7). El
rango entre cuartiles no pasa de 1 % y las dos corridas difieren menos de 1 %.

### Conclusión

| Qué | Esperaba | Medí |
|---|---|---|
| Tiempo por capa con 1 y 2 capas | cerca de 0,53 ms | 0,544 a 0,548 ms |
| Con 6 capas | 0,57 ms | 0,565 ms |
| Con 8 o más | igual o más, hasta 0,60 ms | 0,569 a 0,571 ms |
| ¿Cambia con la cantidad de capas? | Sí | Sí: sube 4,5 % y después no sube más |

- **La caché explica la mitad de la diferencia.** El tiempo por capa sube de 0,545 a 0,570 ms
  justo donde los pesos dejan de entrar en la L3: entre 14 y 27 MB. Con más pesos ya no sube,
  porque todos vienen de la memoria.
- **La otra mitad sigue ahí con un modelo que entra entero en la L3.** Con una sola capa, la
  capa cuesta 0,544 ms y sus operaciones medidas solas suman 0,526: 3,5 % más. Esperaba que
  con pocos pesos la diferencia desapareciera y no desapareció. No sé de dónde sale. Una
  posibilidad sin comprobar es la caché L2, de 512 KB: medida sola, una matriz chica como la de
  `proj` queda ahí, y dentro del modelo la desalojan las otras.
- **El decode en un hilo está limitado por el cálculo, no por la memoria.** Traer los pesos
  desde la memoria le agrega menos de 5 %.

Qué significa para el proyecto:

- **Hoy la memoria no es el problema, pero lo va a ser.** Cada token generado recorre los 20 MB
  de pesos una vez, y eso no cambia cuando el cálculo se acelera. Si las capas lineales corren
  varias veces más rápido con vectorización o con hilos, la parte que es traer los pesos va a
  pesar varias veces más. Es una previsión mía, no una medición.
- **Medir una operación sola es optimista.** Lo que se mida operación por operación, en CPU o
  en GPU, hay que confirmarlo con el modelo entero.

Límites:

- Los pesos son al azar, no los entrenados. Con 6 capas el paso tarda lo mismo que el del
  modelo entrenado en la entrada 6 (3,56 ms), así que no parece cambiar nada.
- Es un solo contexto, de 8 tokens.

### Siguiente

- Repetir esta comparación cuando las capas lineales estén optimizadas, para ver si la memoria
  empieza a pesar como preveo.
- Buscar la mitad que falta: medir un modelo de una capa con las operaciones en el mismo orden
  que el motor.

## 9. Cuánto se aceleran las capas lineales en un hilo

- **Fecha:** 2026-12-14
- **Benchmarks:** `linear_bench`, `prefill_bench`, `decode_bench`, `kernels_bench` y
  `decode_layers_bench`
- **Máquina:** `rtx3060ti`, solo su CPU
- **Datos:** [`linear.csv`](../results/rtx3060ti/linear.csv),
  [`prefill_opt.csv`](../results/rtx3060ti/prefill_opt.csv),
  [`decode_opt.csv`](../results/rtx3060ti/decode_opt.csv),
  [`kernels_opt.csv`](../results/rtx3060ti/kernels_opt.csv) y
  [`decode_layers_opt.csv`](../results/rtx3060ti/decode_layers_opt.csv), en `results/rtx3060ti/`
- **Figuras:** [`linear.png`](../results/rtx3060ti/linear.png),
  [`linear_speedup.png`](../results/rtx3060ti/linear_speedup.png),
  [`prefill_opt.png`](../results/rtx3060ti/prefill_opt.png),
  [`prefill_opt_speedup.png`](../results/rtx3060ti/prefill_opt_speedup.png),
  [`decode_opt.png`](../results/rtx3060ti/decode_opt.png) y
  [`decode_layers_opt.png`](../results/rtx3060ti/decode_layers_opt.png)

### Pregunta

Las capas lineales son más del 92 % del tiempo del motor y corren a 3,1 GFLOP/s. ¿Cuánto más
rápido puede ir el producto de una matriz por un vector en un solo hilo, sin cambiar las
opciones del compilador? ¿Cuánto acelera eso al motor entero? ¿Y pasa a mandar la memoria,
como preveía la entrada 8?

Antes de repartir el trabajo entre hilos o llevarlo a la GPU conviene saber cuánto da un hilo
bien usado: es contra eso que se mide todo lo demás.

### Qué esperaba

Escrito antes de medir ninguna variante, en ninguna máquina. Las variantes:

- **`reference`:** la de hoy. Cada salida es un producto escalar que suma sobre un solo
  acumulador. Medida en la entrada 7: 3,1 GFLOP/s.
- **`unrolled`:** el mismo producto escalar repartido en 8 acumuladores, para que una suma no
  tenga que esperar a la anterior. Espero entre 2 y 3 veces más rápido, de 6 a 9 GFLOP/s, y
  hasta 5 veces si el compilador junta los acumuladores en registros vectoriales. Cambia el
  orden de las sumas, así que el resultado difiere de `reference` en los últimos dígitos:
  alrededor de 10⁻⁶ relativo.
- **`axpy`:** en vez de terminar una salida y pasar a la siguiente, toma una entrada por vez y
  la suma, multiplicada por su columna de pesos, a todas las salidas. Necesita la matriz
  traspuesta. El lazo interno ya no acumula sobre un escalar y el compilador lo puede
  vectorizar de a 4 `float`. Espero entre 4 y 6 veces más rápido que `reference`, de 12 a 19
  GFLOP/s, con una fila y la matriz en la caché. Cada salida recibe las mismas sumas en el
  mismo orden, así que el resultado tiene que ser idéntico bit a bit.
- **`axpy_blocked`:** lo mismo de a 4 filas por pasada, para que cada peso que se trae de la
  memoria se use 4 veces. Con una fila es igual a `axpy`. Con 256 filas espero entre 6 y 10
  veces más rápido que `reference`, de 19 a 31 GFLOP/s. También idéntico bit a bit.

Y con la mejor variante puesta en el motor:

- **Decode.** Si las capas lineales van 5 veces más rápido, lo que hoy son 3,54 ms por token
  bajaría a 0,9 ms solo por el cálculo. Pero cada token recorre 20 MB de pesos, y traerlos de
  la memoria cuesta alrededor de 1 ms. Espero entre 1,0 y 1,6 ms por token: de 2,2 a 3,5 veces
  más rápido.
- **Prefill.** Ahí los pesos se reutilizan entre filas. Espero que un prefill de 256 tokens
  baje de 920 ms a entre 150 y 250 ms: de 3,7 a 6 veces más rápido. Y que por primera vez el
  prefill sea más barato por token que el decode.
- **La memoria.** En la entrada 8 el tiempo por capa subía 4,5 % cuando los pesos dejaban de
  entrar en la caché. Con las capas lineales rápidas espero que esa subida sea de 30 % o más.
- **La atención.** Su tiempo no cambia, así que su parte crece: de 6,8 % del decode con 255
  tokens de contexto a entre 15 y 20 %.

### Qué se compara

Cuatro formas de escribir la misma capa lineal, en un hilo y compiladas con las mismas opciones
(`-O3`, sin `-march=native`):

| Variante | Cómo recorre la matriz | Resultado |
|---|---|---|
| `reference` | Una salida por vez: un producto escalar sobre un acumulador | El de referencia |
| `unrolled` | Una salida por vez, con 8 acumuladores | Suma en otro orden |
| `axpy` | Una entrada por vez sobre todas las salidas, con la matriz traspuesta | Idéntico |
| `axpy_blocked` | Como `axpy`, de a 4 filas por pasada sobre los pesos | Idéntico |

Cada una con las cuatro formas de matriz del modelo, sobre los pesos de la primera capa del
modelo entrenado, y con 1, 4, 16, 64 y 256 filas:

| Capa | Entradas | Salidas | Pesos |
|---|---:|---:|---:|
| `qkv` | 256 | 768 | 0,75 MB |
| `proj` | 256 | 256 | 0,25 MB |
| `fc1` | 256 | 1 024 | 1 MB |
| `fc2` | 1 024 | 256 | 1 MB |

Después, el motor entero con las capas lineales de las dos formas:

- **`cpu_seq`:** el de las entradas 6, 7 y 8, con `reference`.
- **`cpu_opt`:** con `axpy_blocked`. Las matrices se trasponen una sola vez, al construir el
  motor.

Con los dos se repiten las mediciones de esas entradas: prefill, paso de decode, cada operación
por separado y el tiempo por capa según la cantidad de capas.

### Cómo se midió

Mediana de 20 corridas tras 3 de calentamiento, con `std::chrono::steady_clock`. Son dos
corridas completas con la máquina en reposo; los archivos versionados son los de la segunda,
como en las entradas 6 a 8. Las series `cpu_seq` se vuelven a medir aquí, en la misma corrida
que las `cpu_opt`, y por eso estos datos van en archivos nuevos y no pisan los de esas
entradas.

En la misma corrida cada benchmark comprueba que no cambió el resultado: `axpy` y
`axpy_blocked` tienen que dar la salida de `reference` bit a bit, `unrolled` con una diferencia
de menos de 10⁻⁴ relativa, y el motor rápido, los mismos logits que el de referencia.

```
./build/linear_bench --csv results/rtx3060ti/linear.csv
./build/prefill_bench --csv results/rtx3060ti/prefill_opt.csv
./build/decode_bench --csv results/rtx3060ti/decode_opt.csv
./build/kernels_bench --csv results/rtx3060ti/kernels_opt.csv
./build/decode_layers_bench --csv results/rtx3060ti/decode_layers_opt.csv
```

Hubo tres tandas y solo vale la última:

1. **Descartada.** La PC llevaba dos minutos encendida y tenía un juego abierto. Las dos
   corridas no coincidían entre sí: el prefill de 1 token dio 1,16 ms en una y 2,77 en la otra.
2. **Válida, pero con otro ejecutable.** Con la máquina en reposo las corridas coincidieron,
   y apareció algo que no esperaba: la misma función medía distinto en dos benchmarks. Lo
   cuento abajo, en «Un lazo que cruza un límite de 64 bytes». De esa tanda uso solo los
   números de esa sección.
3. **La versionada.** Con la opción de compilación que salió de ese hallazgo.

Desde la segunda tanda, antes de medir se comprueba que no haya ningún juego abierto, que la
CPU esté por debajo de 3 % de uso y que hayan pasado más de 20 minutos desde el arranque.

### Resultado

#### La capa lineal sola

En GFLOP/s, contando una multiplicación y una suma por peso:

| Variante | `qkv` | `proj` | `fc1` | `fc2` | Veces más rápida que `reference` |
|---|---:|---:|---:|---:|---|
| `reference`, 1 fila | 3,13 | 3,13 | 3,13 | 2,85 | |
| `unrolled`, 1 fila | 4,93 | 4,99 | 4,96 | 5,00 | de 1,57 a 1,75 |
| `axpy`, 1 fila | 19,89 | 20,64 | 20,02 | 20,67 | de 6,35 a 7,25 |
| `axpy_blocked`, 1 fila | 19,67 | 20,61 | 20,09 | 20,43 | de 6,28 a 7,16 |
| `axpy`, 256 filas | 19,61 | 20,70 | 19,97 | 20,59 | de 6,28 a 7,20 |
| `axpy_blocked`, 4 filas | 24,84 | 24,82 | 24,81 | 24,67 | de 7,95 a 8,65 |
| `axpy_blocked`, 256 filas | 24,98 | 24,72 | 24,69 | 24,65 | de 7,87 a 8,63 |

`reference` y `unrolled` dan lo mismo con cualquier cantidad de filas. Por peso son 0,64 ns en
`reference` (0,70 en `fc2`), 0,40 en `unrolled`, 0,10 en `axpy` y 0,081 en `axpy_blocked`.

![Tiempo de una capa lineal de 256 a 1024 según cómo se escriba el producto](../results/rtx3060ti/linear.png)

![Cuántas veces más rápida que la forma directa es cada forma de la capa lineal](../results/rtx3060ti/linear_speedup.png)

`axpy` y `axpy_blocked` dan la salida de `reference` bit a bit en los 20 casos. `unrolled`
difiere como mucho en 1,3 · 10⁻⁶ del mayor valor de la salida.

Dispersión: el rango entre cuartiles es de 0,7 % de la mediana en la fila típica y de 2,3 % en
la peor. Entre las dos corridas las medianas cambiaron 0,5 % en la fila típica; la peor,
`axpy_blocked` con `proj` y 64 filas, cambió 6,9 %.

#### El motor entero

Prefill, según el largo del prompt:

| Tokens | `cpu_seq` | `cpu_opt` | Veces más rápido | `cpu_opt` por token | `cpu_opt`, otra corrida |
|---:|---:|---:|---:|---:|---:|
| 1 | 3,49 ms | 1,24 ms | 2,82 | 1,238 ms | 1,20 ms |
| 8 | 26,82 ms | 4,03 ms | 6,66 | 0,504 ms | 3,97 ms |
| 32 | 106,5 ms | 17,27 ms | 6,17 | 0,540 ms | 16,49 ms |
| 64 | 213,1 ms | 37,58 ms | 5,67 | 0,587 ms | 36,69 ms |
| 128 | 434,0 ms | 83,11 ms | 5,22 | 0,649 ms | 82,96 ms |
| 256 | 887,2 ms | 189,5 ms | 4,68 | 0,740 ms | 188,8 ms |

![Tiempo del prefill con las capas lineales directas y con las rápidas](../results/rtx3060ti/prefill_opt.png)

![Cuántas veces más rápido es el prefill con las capas lineales rápidas](../results/rtx3060ti/prefill_opt_speedup.png)

Un paso de decode con KV cache, según los tokens que ya hay en el contexto:

| Contexto | `cpu_seq` | `cpu_opt` | Veces más rápido | `cpu_opt`, otra corrida | `cpu_opt` con ventana de 64 |
|---:|---:|---:|---:|---:|---:|
| 1 | 3,518 ms | 1,305 ms | 2,70 | 1,249 ms | 1,242 ms |
| 8 | 3,595 ms | 1,305 ms | 2,75 | 1,206 ms | 1,277 ms |
| 32 | 3,567 ms | 1,295 ms | 2,75 | 1,288 ms | 1,350 ms |
| 64 | 3,626 ms | 1,334 ms | 2,72 | 1,402 ms | 1,362 ms |
| 128 | 3,723 ms | 1,542 ms | 2,42 | 1,484 ms | 1,339 ms |
| 255 | 3,921 ms | 1,688 ms | 2,32 | 1,690 ms | 1,358 ms |

![Tiempo de un paso de decode con KV cache, con las capas lineales directas y con las rápidas](../results/rtx3060ti/decode_opt.png)

Sin el cache, recalcular la secuencia con 255 tokens de contexto tarda 885,5 ms con `cpu_seq`
y 190,0 ms con `cpu_opt`. El cache hace el paso 226 veces más rápido en el primero y 113 veces
en el segundo.

Dispersión: en el decode el rango entre cuartiles de `cpu_seq` es de 1,2 % en la fila típica y
el de `cpu_opt`, de 2,9 %, con 6,7 % en la peor. En el prefill, de 0,6 a 1,3 % y de 2,1 a
4,4 %. Entre las dos corridas el decode de `cpu_seq` cambió 0,3 % en la fila típica y 1,5 % en
la peor; el de `cpu_opt`, 2,0 % y 7,5 %. El motor rápido mide con más ruido que el de
referencia.

La línea base repite la de la entrada 6 solo en parte: el decode de `cpu_seq` queda a 1,6 % o
menos de lo versionado ahí, pero el prefill sale entre 3,5 y 4,9 % más rápido. Esa entrada ya
había visto que el prefill se movía entre 3 y 5 % de una corrida a otra.

#### En qué se va el tiempo ahora

Con el motor rápido, cada operación medida sola y multiplicada por las veces que se usa:

| Operación | Prefill de 256 tokens | Parte | Decode con 255 de contexto | Parte |
|---|---:|---:|---:|---:|
| Capas lineales, las cuatro de cada capa | 97,3 ms | 69,1 % | 0,467 ms | 60,5 % |
| Atención | 30,9 ms | 21,9 % | 0,241 ms | 31,2 % |
| GELU | 10,1 ms | 7,2 % | 0,028 ms | 3,7 % |
| Logits, de 256 a 1024 | 0,03 ms | 0,0 % | 0,026 ms | 3,4 % |
| LayerNorm | 1,9 ms | 1,4 % | 0,008 ms | 1,0 % |
| Convolución, sumas, embeddings y guardar claves y valores | 0,6 ms | 0,4 % | 0,002 ms | 0,3 % |
| **Suma** | **140,9 ms** | | **0,772 ms** | |
| El modelo entero, medido | 189,1 ms | | 1,703 ms | |

La suma queda 25,5 % por debajo del prefill medido entero y 54,6 % por debajo del paso de
decode. En la otra corrida, 25,6 % y 55,0 %. Con `cpu_seq`, en esta misma corrida, queda 5,6 %
y 8,9 % por debajo, como en la entrada 7.

En tiempo, lo que no está en ninguna operación medida sola es:

| | `cpu_seq` | `cpu_opt` |
|---|---:|---:|
| Prefill de 256 tokens | 49,6 ms | 48,2 ms |
| Paso de decode con 255 de contexto | 0,347 ms | 0,930 ms |

#### El tiempo por capa según cuántos pesos hay

El experimento de la entrada 8, con las dos formas: un paso de decode con 8 tokens de contexto
en modelos de pesos al azar que solo cambian en la cantidad de capas.

| Capas | Pesos | `cpu_seq`, por capa | `cpu_opt`, por capa | `cpu_opt`, otra corrida | Veces más rápido |
|---:|---:|---:|---:|---:|---:|
| 1 | 4,5 MB | 0,539 ms | 0,088 ms | 0,087 ms | 6,11 |
| 2 | 7,6 MB | 0,529 ms | 0,095 ms | 0,095 ms | 5,57 |
| 4 | 14,0 MB | 0,539 ms | 0,162 ms | 0,159 ms | 3,34 |
| 6 | 20,3 MB | 0,552 ms | 0,230 ms | 0,220 ms | 2,40 |
| 8 | 26,6 MB | 0,556 ms | 0,252 ms | 0,246 ms | 2,21 |
| 12 | 39,3 MB | 0,555 ms | 0,243 ms | 0,235 ms | 2,28 |
| 16 | 52,0 MB | 0,556 ms | 0,234 ms | 0,229 ms | 2,37 |

![Tiempo por capa de un paso de decode según la cantidad de capas, con las dos formas de la capa lineal](../results/rtx3060ti/decode_layers_opt.png)

Lo que se hace fuera de las capas tarda 0,168 ms con `cpu_seq` y 0,027 ms con `cpu_opt`. El
rango entre cuartiles no pasa de 2,8 %, salvo con 4 capas en `cpu_opt`: 4,1 % en esta corrida
y 7,7 % en la otra. En la segunda tanda ese mismo punto dio 0,221 ms en una corrida, con 24 %
de rango, y 0,156 en la otra.

#### Un lazo que cruza un límite de 64 bytes

En la segunda tanda `kernels_bench` y `linear_bench` midieron la misma función, `linear_axpy`
con una fila, sobre las mismas matrices, y no coincidieron:

| Capa | En `linear_bench` | En `kernels_bench` | Diferencia |
|---|---:|---:|---:|
| `qkv` | 20,2 µs | 25,9 µs | +28 % |
| `proj` | 6,4 µs | 10,0 µs | +57 % |
| `fc1` | 26,6 µs | 34,0 µs | +28 % |
| `fc2` | 25,5 µs | 39,9 µs | +56 % |

Con 4 filas o más, que usan otro lazo, sí coincidían. Antes de encontrar la causa descarté
otras tres con un programa aparte:

- **Los datos.** Con entradas al azar o con las activaciones reales del modelo, una fila de
  `qkv` tarda entre 19,7 y 19,8 µs. En pesos y activaciones no hay ningún valor denormal.
- **En qué buffer están los datos.** Copiar las activaciones al buffer de las entradas al azar,
  o al revés, no cambia nada.
- **La distancia entre la salida y los pesos.** Barrí esa distancia módulo 4096 bytes: el
  tiempo sube como mucho 16 %, cuando es de 16 bytes, y menos de 7 % en las demás.

La causa es dónde queda el código. El lazo interno de `linear_axpy` ocupa 27 bytes. Al agregar
unas líneas a `linear_bench`, sin tocar el kernel, pasó de 20 a 15,3 GFLOP/s. En ese
ejecutable, y en el de `kernels_bench`, el lazo empezaba en el byte 48 de un bloque de 64 y
cruzaba al siguiente. Compilando con `-falign-loops=64` el lazo empieza en el byte 0 en los dos
y los dos miden lo mismo:

| | `axpy` con 1 fila, en `linear_bench` | `qkv`, 1 fila, en `kernels_bench` |
|---|---:|---:|
| Opciones de antes, lazo en el byte 48 | de 15,3 a 15,5 GFLOP/s | 25,7 µs |
| Con `-falign-loops=64`, lazo en el byte 0 | de 19,9 a 20,6 GFLOP/s | 21,2 µs |

`reference`, `unrolled` y `axpy_blocked` con 256 filas no cambiaron con la opción. El paso de
decode del modelo entero tampoco: 1,78 ms sin ella y 1,71 con ella, dentro del ruido.

La opción quedó fija para todo el proyecto en `CMakeLists.txt`, y la tanda versionada se midió
con ella. En esa tanda los dos benchmarks coinciden a menos de 1,5 % en las cuatro capas.

### Conclusión

| Qué | Esperaba | Medí |
|---|---|---|
| `unrolled` | de 2 a 3 veces, hasta 5 | 1,6 veces; 1,75 en `fc2` |
| Diferencia de `unrolled` con `reference` | alrededor de 10⁻⁶ relativo | 1,3 · 10⁻⁶ |
| `axpy` con una fila | de 4 a 6 veces, de 12 a 19 GFLOP/s | de 6,35 a 7,25 veces, de 19,9 a 20,7 GFLOP/s |
| `axpy_blocked` con 256 filas | de 6 a 10 veces, de 19 a 31 GFLOP/s | de 7,87 a 8,63 veces, de 24,65 a 24,98 GFLOP/s |
| `axpy` idéntico bit a bit | Sí | Sí en la PC; en la Mac, solo con una opción nueva |
| Paso de decode | de 1,0 a 1,6 ms, de 2,2 a 3,5 veces | de 1,30 a 1,69 ms, de 2,3 a 2,75 veces |
| Prefill de 256 tokens | de 150 a 250 ms, de 3,7 a 6 veces | 189,5 ms, 4,7 veces |
| ¿El prefill pasa a ser más barato por token? | Sí | Sí, desde 8 tokens: de 0,50 a 0,74 ms contra 1,30 a 1,69 |
| Subida del tiempo por capa fuera de la caché | 30 % o más | de 160 a 185 % |
| Parte de la atención en el decode con 255 tokens | de 15 a 20 % | 31 % de la suma; 14 % del paso medido |

- **Cambiar el orden de los lazos dio 8 veces, sin tocar el conjunto de instrucciones.** La
  forma directa suma cada salida sobre un solo acumulador y cada suma espera a la anterior.
  Recorriendo la matriz por entradas, el compilador usa las instrucciones de a 4 `float`
  (`mulps` y `addps`) que con la forma directa no podía usar sin cambiar el orden de las sumas.
- **El motor ganó mucho menos que el kernel: 2,3 a 2,75 veces en el decode.** Las capas
  lineales, con los logits, eran el 92 % de lo que suman las operaciones y ahora son el 64 %.
  Y más de la mitad del paso, 0,93 ms de 1,70, ya no está en ninguna operación medida sola.
- **Esa mitad coincide con lo que cuesta traer los pesos de la memoria.** Con 1 y 2 capas,
  cuando los pesos entran en la caché L3, una capa tarda 0,088 a 0,095 ms. Con 6 o más tarda
  de 0,23 a 0,25 ms: entre 2,6 y 2,85 veces lo que con una, por el mismo cálculo. Seis capas
  a 0,14 ms de más cada una son 0,85 ms, cerca de los 0,93 que faltan. Una capa son 3,2 MB de
  pesos: fuera de la caché el motor los recorre a unos 13 GB por segundo, y dentro, a 36.
- **Con la forma directa la memoria no se notaba:** esa subida era de 3 a 5 %. Mi explicación,
  sin comprobar, es que el cálculo era tan lento que los pesos llegaban a tiempo.
- **El prefill ganó más, de 4,7 a 6,7 veces,** porque reutiliza cada peso en todas las filas.
  Por token cuesta ahora menos de la mitad que el decode. La ganancia baja con el largo del
  prompt porque la atención, que no cambió, crece con el cuadrado.

En qué me equivoqué:

- **`unrolled` rinde la mitad de lo que esperaba.** Supuse que con 8 acumuladores las sumas se
  solaparían. Miré el código que genera g++ 10.5: multiplica de a 4 (`mulps`, 9 veces en la
  función) pero suma de a un valor (`addss`, 71 veces, y ningún `addps`), con muchas
  instrucciones para reordenar los datos entre una cosa y la otra.
- **«Idéntico bit a bit» no era gratis.** En la Mac `axpy` no daba los mismos bits que
  `reference`: el compilador fundía la multiplicación con la suma en un lazo y en el otro no.
  Con `-ffp-contract=off`, fija para todo el proyecto, sí los da. En la PC los errores contra
  PyTorch quedaron iguales a los de la entrada 5: 1,34 · 10⁻⁵ como máximo.
- **No preví que la posición del código cambiara la medición.** El mismo kernel midió hasta
  57 % más lento según cuánto código se enlazó antes que él.
- **`axpy_blocked` no gana por lo que pensaba.** Lo escribí para traer cada peso de la memoria
  una vez cada 4 filas. Pero sobre `axpy` gana casi lo mismo con la matriz de 0,25 MB, que
  entra en la caché L2 (19 %), que con las de 1 MB (20 y 24 %), y no gana más con más filas.
  No parece ser la memoria. No comprobé qué es.
- **La atención pesa más de lo previsto entre las operaciones,** 31 % y no 15 a 20, porque las
  capas lineales con una fila quedaron más rápidas de lo que supuse.

Qué significa para el proyecto:

- **En el decode, acelerar más el cálculo ya no alcanza.** Cada token recorre 20 MB de pesos.
  Más hilos o instrucciones más anchas atacan la parte que ya es la menor. Es una previsión
  mía; se comprueba con el motor de varios hilos.
- **Agrupar peticiones sí ataca el problema.** Varias filas por pasada reutilizan los pesos:
  es lo que hace el prefill, y por eso le cuesta menos de la mitad por token. El servidor,
  que agrupa los pasos de decode de las peticiones activas, debería ganar por lo mismo.
- **Las opciones de compilación quedan fijas y declaradas:** `-O3`, `-ffp-contract=off` y
  `-falign-loops=64`, sin `-march=native`.
- **Toda medición de un kernel se confirma en dos ejecutables,** o con el modelo entero.

Límites:

- El compilador usa solo las instrucciones de a 4 `float`. Con `-march=native` serían de a 8,
  y no lo medí.
- No sé qué son los 48 a 50 ms del prefill que no están en ninguna operación. Son los mismos
  con las dos formas, así que no vienen de las capas lineales, y pasaron de 5,6 % a 25,5 % del
  total.
- Con 6 capas, el modelo de pesos al azar tarda de 1,35 a 1,41 ms por paso, y el entrenado,
  con el mismo contexto, de 1,21 a 1,31. Con la forma directa la diferencia es de 3 % y en el
  otro sentido. No sé la causa.
- Con 4 capas los pesos ocupan 14 MB y la caché 16: el punto cae justo en el borde y es el
  menos repetible.
- Una sola máquina y un solo compilador.

### Siguiente

- El motor con varios hilos, y con él la comprobación de que el decode no escala porque lo
  limita la memoria.
- Buscar los 48 ms del prefill: medir el modelo con una operación menos cada vez.
- Vectorizar la atención igual que las capas lineales, si después de los hilos sigue siendo
  la operación que más pesa en el decode.

## 10. Cuánto ayudan los hilos al motor de CPU

- **Fecha:** 2026-12-15
- **Benchmarks:** `pool_bench`, `kernels_threads_bench` y `engine_threads_bench`
- **Máquina:** `rtx3060ti`, solo su CPU
- **Datos:** [`pool.csv`](../results/rtx3060ti/pool.csv),
  [`kernels_threads.csv`](../results/rtx3060ti/kernels_threads.csv) y
  [`engine_threads.csv`](../results/rtx3060ti/engine_threads.csv), en `results/rtx3060ti/`, y
  los de control en [`threads_control/`](../results/rtx3060ti/threads_control)
- **Figuras:** [`pool_gelu.png`](../results/rtx3060ti/pool_gelu.png),
  [`pool_scaling.png`](../results/rtx3060ti/pool_scaling.png),
  [`kernels_threads_scaling.png`](../results/rtx3060ti/kernels_threads_scaling.png),
  [`kernels_threads_rows.png`](../results/rtx3060ti/kernels_threads_rows.png),
  [`engine_threads_prefill_scaling.png`](../results/rtx3060ti/engine_threads_prefill_scaling.png)
  y [`engine_threads_decode.png`](../results/rtx3060ti/engine_threads_decode.png)

### Pregunta

El motor usa un solo núcleo de los 8 que tiene la máquina. ¿Cuánto más rápido va si cada
operación se reparte entre varios hilos? ¿Desde qué tamaño de trabajo conviene repartir? ¿Y es
cierto lo que preveía la entrada 9, que al decode de una secuencia los hilos casi no lo ayudan?

Es la versión `CPU-mt` que pide el enunciado: contra ella se mide desde qué tamaño gana la GPU.

### Qué esperaba

Escrito antes de escribir el pool de hilos y de medir nada con más de un hilo. Lo que sé de la
máquina: 8 núcleos con 2 hilos cada uno, en dos grupos de 4 núcleos con 16 MB de caché L3 por
grupo, 512 KB de L2 por núcleo, y la memoria en dos canales de DDR4 a 2133 MT/s, que dan como
máximo teórico 34 GB por segundo. De la entrada 9: un hilo recorre los pesos a 36 GB por segundo
cuando están en la caché y a unos 13 cuando no.

El pool crea sus hilos una vez. Para repartir un trabajo los despierta con una
`condition_variable` y espera con otra a que terminen; nadie espera dando vueltas.

- **Lo que cuesta repartir.** Despertar a los hilos y esperar al último, sin que hagan nada:
  espero entre 10 y 50 µs, más con más hilos. Es lo que tarda el sistema en poner a correr un
  hilo dormido.
- **Desde qué tamaño conviene.** Con la GELU, que cuesta 4,6 ns por valor y no depende de la
  memoria: espero que repartir empiece a ganar entre 4 000 y 20 000 valores, es decir cuando el
  trabajo en un hilo dura entre 20 y 90 µs. Con un millón de valores, entre 7 y 7,8 veces más
  rápido con 8 hilos y entre 8,5 y 10 con 16.
- **La capa lineal con 256 filas.** Los pesos están en la caché y el trabajo dura milisegundos:
  espero entre 6 y 7,5 veces con 8 hilos, de 150 a 190 GFLOP/s, y con 16 hilos como mucho 20 %
  más, porque los dos hilos de un núcleo comparten las mismas unidades de cálculo.
- **Por filas o por salidas.** La capa se puede repartir dando a cada hilo un grupo de filas, y
  entonces cada uno recorre la matriz entera, o un grupo de salidas, y entonces cada uno recorre
  solo su franja de la matriz: con 8 hilos, 128 KB de la de 1 MB, que entran en su L2. Espero
  que por salidas sea entre 0 y 15 % más rápido con 256 filas, y mucho más con 4 y 16 filas,
  donde por filas no hay trabajo para todos los hilos.
- **La capa lineal con una fila,** que es la del decode. El trabajo entero dura entre 6 y 27 µs,
  lo mismo que cuesta despertar a los hilos. Espero que no gane: entre 0,5 y 1,5 veces la
  velocidad de un hilo, y peor con 16 hilos que con 2.
- **Prefill de 256 tokens.** En un hilo tarda 189,5 ms, y de esos solo 141 están en operaciones
  que se pueden repartir; de los otros 48 no sé qué son. Si no se reparten, con 8 hilos quedan
  48 + 141 / 8 = 66 ms, 2,9 veces. Si se reparten, 24 ms, 8 veces. Espero entre 3 y 6 veces,
  de 30 a 65 ms. El resultado dice además algo de esos 48 ms.
- **Paso de decode.** En un hilo tarda de 1,30 a 1,69 ms, repartidos en unas 31 operaciones de
  entre 6 y 40 µs cada una. Repartir cada una cuesta lo mismo que hacerla. Y la parte que más
  pesa, traer los pesos de la memoria, puede ganar como mucho 2 veces o poco más: de los 13 GB
  por segundo que ya usa un hilo a los 34 que da la memoria. Espero que el mejor número de
  hilos deje el paso entre 0,9 y 1,4 veces más rápido, y que con 16 hilos sea más lento que
  con uno. O sea: los hilos no ayudan al decode de una sola secuencia.
- **El tiempo por capa según cuántos pesos hay,** con hilos. Espero que el salto siga donde
  estaba, cuando los pesos pasan de 16 MB, y que fuera de la caché los hilos ganen menos de 2
  veces.
- **La memoria.** Sumar un arreglo de 256 MB: espero entre 10 y 14 GB por segundo con un hilo y
  entre 20 y 28 con 8.
- **Los mismos bits.** Con cualquier cantidad de hilos el motor tiene que dar exactamente los
  logits del de un hilo: cada salida la calcula un solo hilo, con las mismas sumas en el mismo
  orden.

Una posibilidad que no espero, pero anoto porque el experimento la puede mostrar: repartiendo
por salidas, cada hilo recorre siempre la misma franja de cada matriz. Ocho hilos en los dos
grupos de núcleos tienen entre todos 32 MB de L3, y los pesos son 20 MB. Si cada hilo se
quedara en su núcleo, los pesos podrían vivir en la caché y el límite de la memoria
desaparecería: el salto del tiempo por capa se correría de 16 MB a cerca de 32. No lo espero
porque los hilos no están fijados a un núcleo y el contenedor corre dentro de una máquina
virtual.

### Qué se compara

El pool y el motor con 1, 2, 4, 8 y 16 hilos. Con un hilo no hay pool: es el motor de la
entrada 9.

**El pool solo** (`pool_bench`):

- un lazo vacío con una parte por hilo: lo que cuesta repartir;
- la GELU sobre n valores, de 256 a un millón, en tantas partes como hilos: cálculo sin memoria;
- la suma de un arreglo de 256 MB: memoria sin cálculo.

**Cada operación** (`kernels_threads_bench`), con 1, 4, 16, 64 y 256 filas, repartiendo
siempre, aunque el trabajo sea chico:

| Reparto | Operación | Qué le toca a cada hilo |
|---|---|---|
| `by_rows` | Capa lineal | Un grupo de filas, de a 4; recorre la matriz entera |
| `by_outputs` | Capa lineal | Un grupo de salidas, de a 16; recorre su franja de la matriz |
| `by_outputs_shared_lines` | Capa lineal | Lo mismo, con la salida corrida media línea de caché |
| `by_pairs` | Atención | Pares de fila y cabeza, intercalados |
| `by_values` | GELU | Un tramo de valores |
| `by_rows` | LayerNorm | Un grupo de filas |

En `by_outputs` la salida empieza en un límite de línea de caché, de 64 bytes, y dos hilos
nunca escriben en la misma línea. En `by_outputs_shared_lines` el límite entre dos franjas cae
en el medio de una línea y los dos hilos escriben en ella: es la misma cuenta con falso
compartido.

**El motor entero** (`engine_threads_bench`), de dos maneras:

- **Repartiendo cuando conviene,** que es como queda el motor: una operación se reparte solo
  si a cada hilo le toca el trabajo de unos 75 µs. Las capas lineales, por filas.
- **Repartiendo siempre** (las variantes `_split_always`): todo lo que se puede repartir se
  reparte. Con menos de 8 filas las capas lineales se reparten por salidas.

Con las dos se mide el prefill, el paso de decode y el paso de decode en modelos de 1 a 16
capas con pesos al azar, el experimento de la entrada 8.

### Cómo se midió

Mediana de 20 corridas tras 3 de calentamiento, con `std::chrono::steady_clock`. Son dos
corridas completas con la máquina en reposo y se versiona la segunda. En la misma corrida cada
benchmark comprueba que con cualquier cantidad de hilos sale lo mismo que con uno, valor por
valor.

```
./build/pool_bench --csv results/rtx3060ti/pool.csv
./build/kernels_threads_bench --csv results/rtx3060ti/kernels_threads.csv
./build/engine_threads_bench --csv results/rtx3060ti/engine_threads.csv
```

En la misma tanda se corrieron, sin cambios, `linear_bench`, `decode_bench` y `prefill_bench`
de la entrada 9, para comprobar que el motor de un hilo no cambió. Sus datos están en
`results/rtx3060ti/threads_control/`.

Antes hubo dos tandas de exploración, de una corrida cada una, que no se versionan. Sirvieron
para corregir el diseño y cuento qué mostraron en «Lo que salió mal».

Antes de cada tanda se comprobó dos veces que no hubiera ningún juego abierto y que la CPU
estuviera en reposo: 1 % de uso en promedio, con picos de hasta 7 %.

### Resultado

#### Lo que cuesta repartir

Un lazo con una parte por hilo que no hace nada:

| Hilos | Tiempo | En la otra corrida |
|---:|---:|---:|
| 2 | 51,6 µs | 52,0 µs |
| 4 | 84,3 µs | 85,4 µs |
| 8 | 140,8 µs | 141,2 µs |
| 16 | 252,9 µs | 253,9 µs |

Los cuatro puntos caen a menos de 6 % de la recta 22 + 14,5 µs por hilo.

#### Desde qué tamaño conviene

La GELU sobre n valores, que en un hilo cuesta de 4,01 a 4,07 ns por valor en todos los tamaños:

| Valores | Un hilo | Con 2 | Con 4 | Con 8 | Con 16 |
|---:|---:|---:|---:|---:|---:|
| 256 | 1,03 µs | 0,02 | 0,01 | 0,01 | 0,00 |
| 4 096 | 16,4 µs | 0,27 | 0,19 | 0,11 | 0,06 |
| 16 384 | 66,5 µs | 0,79 | 0,66 | 0,43 | 0,25 |
| 65 536 | 265,8 µs | 1,42 | 1,75 | 1,46 | 0,92 |
| 262 144 | 1,06 ms | 1,81 | 2,96 | 3,36 | 2,83 |
| 1 048 576 | 4,27 ms | 1,95 | 3,60 | 5,90 | 6,05 |

Las columnas de hilos dicen cuántas veces más rápido que con uno. Repartir empieza a ganar
entre 16 384 y 65 536 valores: entre 66 y 266 µs de trabajo en un hilo.

![Tiempo de la GELU sobre n valores repartida entre hilos](../results/rtx3060ti/pool_gelu.png)

Las líneas horizontales de la figura son el lazo vacío de cada cantidad de hilos: el piso que
se paga por repartir, haya mucho o poco trabajo.

El tiempo repartido se parece a la suma del trabajo dividido entre los hilos y el lazo vacío.
Desde 16 384 valores, con 2 y 4 hilos lo medido queda a 3 % o menos de esa suma. Con 8 hilos
tarda entre 3 y 16 % más que ella.

![Cuánto se gana con más hilos al calcular y al leer memoria](../results/rtx3060ti/pool_scaling.png)

#### La memoria

Sumar un arreglo de 256 MB:

| Hilos | Tiempo | Memoria leída |
|---:|---:|---:|
| 1 | 15,70 ms | 17,1 GB/s |
| 2 | 10,03 ms | 26,8 GB/s |
| 4 | 9,31 ms | 28,8 GB/s |
| 8 | 9,45 ms | 28,4 GB/s |
| 16 | 9,80 ms | 27,4 GB/s |

La memoria se satura con 2 a 4 hilos, 1,7 veces por encima de lo que lee uno solo.

#### Cada operación con 256 filas

Cuántas veces más rápido que con un hilo:

| Operación | Un hilo | Con 2 | Con 4 | Con 8 | Con 16 |
|---|---:|---:|---:|---:|---:|
| `qkv`, por filas | 4,08 ms | 1,95 | 3,58 | 5,79 | 5,51 |
| `proj`, por filas | 1,37 ms | 1,85 | 3,13 | 3,83 | 3,56 |
| `fc1`, por filas | 5,52 ms | 1,96 | 3,63 | 6,18 | 5,11 |
| `fc2`, por filas | 5,51 ms | 1,95 | 3,66 | 6,15 | 5,66 |
| Atención | 5,26 ms | 1,97 | 3,64 | 5,80 | 6,65 |
| GELU | 1,77 ms | 1,69 | 2,89 | 3,73 | 3,93 |
| LayerNorm | 0,108 ms | 0,99 | 0,94 | 0,63 | 0,39 |

Con 8 hilos las capas lineales llegan a 143, 94, 150 y 150 GFLOP/s, desde 24,3 a 24,7 con
uno. En la otra corrida las cuatro ganaron 5,59, 3,68, 5,80 y 5,35 veces con 8 hilos: es la
medición que más cambió entre corridas, hasta 15 %.

![Cuánto gana cada operación con más hilos, con 256 filas](../results/rtx3060ti/kernels_threads_scaling.png)

La capa lineal repartida por salidas, con y sin falso compartido, frente a por filas. Todo
contra la capa en un hilo:

| Capa | Reparto | Con 2 | Con 4 | Con 8 | Con 16 |
|---|---|---:|---:|---:|---:|
| `fc2`, 256 salidas | por filas | 1,95 | 3,66 | 6,15 | 5,66 |
| | por salidas | 1,58 | 2,39 | 3,93 | 3,34 |
| | por salidas, compartiendo líneas | 0,54 | 1,73 | 1,98 | 1,33 |
| `proj`, 256 salidas | por filas | 1,85 | 3,13 | 3,83 | 3,56 |
| | por salidas | 1,71 | 2,75 | 3,20 | 2,45 |
| | por salidas, compartiendo líneas | 0,57 | 1,46 | 2,67 | 1,70 |
| `fc1`, 1 024 salidas | por filas | 1,96 | 3,63 | 6,18 | 5,11 |
| | por salidas | 1,15 | 3,09 | 4,67 | 4,43 |
| | por salidas, compartiendo líneas | 1,05 | 3,16 | 4,69 | 4,25 |
| `qkv`, 768 salidas | por filas | 1,95 | 3,58 | 5,79 | 5,51 |
| | por salidas | 1,05 | 3,07 | 5,09 | 4,58 |
| | por salidas, compartiendo líneas | 1,06 | 3,23 | 4,53 | 3,25 |

Con 8 hilos, por salidas tarda 14, 20, 32 y 56 % más que por filas en `qkv`, `proj`, `fc1` y
`fc2`.

#### Cada operación con pocas filas

Con una fila, que es la del decode, repartir por salidas contra hacerla en un hilo:

| Operación | Un hilo | Con 2 | Con 4 | Con 8 | Con 16 |
|---|---:|---:|---:|---:|---:|
| `qkv` | 21,2 µs | 0,28 | 0,22 | 0,14 | 0,08 |
| `proj` | 6,5 µs | 0,11 | 0,07 | 0,04 | 0,02 |
| `fc1` | 26,7 µs | 0,31 | 0,25 | 0,16 | 0,10 |
| `fc2` | 26,2 µs | 0,31 | 0,26 | 0,16 | 0,10 |
| Atención, una consulta sobre 256 claves | 41,1 µs | 0,54 | 0,42 | 0,42 | 0,41 |

Repartida, la capa de una fila tarda entre 61 y 86 µs con 2 hilos y entre 265 y 273 con 16:
poco más que el lazo vacío.

La atención no baja de 0,41 porque con 4 cabezas se reparte como mucho entre 4 hilos.

`fc1` según las filas, con 8 hilos, frente a un hilo:

| Filas | Un hilo | Por filas | Por salidas |
|---:|---:|---:|---:|
| 1 | 26,7 µs | 1,01 | 0,16 |
| 4 | 85,5 µs | 1,00 | 0,51 |
| 16 | 342 µs | 1,80 | 1,60 |
| 64 | 1,38 ms | 3,61 | 3,29 |
| 256 | 5,52 ms | 6,18 | 4,67 |

Por filas, con 1 y 4 filas no hay nada que repartir y el trabajo lo hace un hilo.

![Tiempo de la capa lineal de 256 a 1024 en un hilo y repartida entre 8](../results/rtx3060ti/kernels_threads_rows.png)

#### El motor entero

El prefill, repartiendo cuando conviene:

| Tokens | Un hilo | Con 2 | Con 4 | Con 8 | Con 16 | Lo mejor |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 1,24 ms | 1,21 ms | 1,22 ms | 1,23 ms | 1,23 ms | igual que uno |
| 8 | 4,14 ms | 3,60 ms | 3,75 ms | 3,89 ms | 3,92 ms | 1,15 veces, con 2 |
| 32 | 17,3 ms | 11,4 ms | 10,7 ms | 11,9 ms | 12,0 ms | 1,62 veces, con 4 |
| 64 | 37,9 ms | 22,3 ms | 15,8 ms | 15,6 ms | 16,1 ms | 2,42 veces, con 8 |
| 128 | 83,5 ms | 48,8 ms | 29,2 ms | 21,8 ms | 22,6 ms | 3,84 veces, con 8 |
| 256 | 190,3 ms | 104,9 ms | 60,8 ms | 40,4 ms | 34,5 ms | 5,52 veces, con 16 |

Con 256 tokens y 8 hilos son 4,72 veces. En la otra corrida, 4,57 con 8 hilos y 5,36 con 16.

![Cuánto gana el prefill con más hilos, según el largo del prompt](../results/rtx3060ti/engine_threads_prefill_scaling.png)

Repartiendo siempre, el prefill de 1 token tarda 2,47 ms con 2 hilos y 9,10 ms con 16, contra
1,26 con uno. El de 256 tokens gana 4,53 veces con 8 hilos y 5,02 con 16: algo menos que
repartiendo cuando conviene.

Un paso de decode:

| Contexto | Un hilo | Cuando conviene, 2 a 16 hilos | Siempre, con 2 | Siempre, con 4 | Siempre, con 8 | Siempre, con 16 |
|---:|---:|---|---:|---:|---:|---:|
| 1 | 1,42 ms | de 1,41 a 1,43 ms | 2,45 ms | 3,58 ms | 5,71 ms | 9,26 ms |
| 32 | 1,49 ms | de 1,49 a 1,51 ms | 2,63 ms | 3,76 ms | 5,82 ms | 9,29 ms |
| 128 | 1,67 ms | de 1,67 a 1,71 ms | 2,56 ms | 3,56 ms | 5,76 ms | 9,33 ms |
| 255 | 1,86 ms | de 1,86 a 1,90 ms | 2,61 ms | 3,58 ms | 5,82 ms | 9,26 ms |

Repartiendo cuando conviene, un paso de decode no reparte nada: ninguna de sus operaciones
llega al mínimo. El motor con hilos tarda lo mismo que con uno, a menos de 3 %.

![Tiempo de un paso de decode según los hilos](../results/rtx3060ti/engine_threads_decode.png)

Repartiendo siempre, un paso tiene 37 operaciones repartidas. Con 16 hilos, 37 lazos vacíos
de 253 µs son 9,4 ms: casi todo el paso es despertar hilos.

Dispersión: el rango entre cuartiles es de 1,6 % de la mediana en la fila típica de
`pool_bench` y de `kernels_threads_bench` y de 2,3 % en la de `engine_threads_bench`. Entre
las dos corridas las medianas cambiaron 0,5 %, 0,7 % y 2,5 % en la fila típica. Las peores,
sin contar la GELU de valores anchos de «Lo que salió mal»: 15 % en `fc2` por filas con 256
filas y 8 hilos, y 11 % en un paso de decode.

#### El tiempo por capa según cuántos pesos hay

Un paso de decode con 8 tokens de contexto, en modelos con pesos al azar:

| Capas | Pesos | Un hilo | Siempre, con 2 | Siempre, con 4 | Siempre, con 8 |
|---:|---:|---:|---:|---:|---:|
| 1 | 4,5 MB | 0,117 ms | 0,498 ms | 0,689 ms | 1,075 ms |
| 2 | 7,6 MB | 0,210 ms | 0,932 ms | 1,257 ms | 1,960 ms |
| 4 | 14,0 MB | 0,605 ms | 1,445 ms | 2,346 ms | 3,764 ms |
| 8 | 26,6 MB | 1,952 ms | 3,195 ms | 4,471 ms | 7,491 ms |
| 16 | 52,0 MB | 3,720 ms | 6,324 ms | 9,005 ms | 15,341 ms |

Lo que agrega cada capa:

| | Un hilo | Siempre, con 2 | Siempre, con 4 | Siempre, con 8 |
|---|---:|---:|---:|---:|
| De 1 a 2 capas, con los pesos en la caché | 0,093 ms | 0,433 ms | 0,569 ms | 0,886 ms |
| De 8 a 16 capas, fuera de la caché | 0,221 ms | 0,391 ms | 0,567 ms | 0,981 ms |

Repartiendo cuando conviene los tiempos son los de un hilo, porque el paso no se reparte.

#### El motor de un hilo no cambió, pero su decode no mide siempre igual

Los benchmarks de la entrada 9, sin cambios y en la misma tanda, contra lo versionado ahí:

| Benchmark | Serie | Diferencia con la entrada 9 |
|---|---|---|
| `linear_bench` | las cuatro variantes | de −1,1 a +3,1 % |
| `prefill_bench` | `cpu_seq` | de −0,9 a +0,9 % |
| `prefill_bench` | `cpu_opt` | de −1,1 a +5,8 % |
| `decode_bench` | `cpu_seq` | de −0,9 a +1,1 % |
| `decode_bench` | `cpu_opt` | de −7,7 a +9,0 % |

El mismo motor de un hilo, en la misma corrida y en dos ejecutables:

| Contexto | En `decode_bench` | En `engine_threads_bench` | Diferencia |
|---:|---:|---:|---:|
| 1 | 1,205 ms | 1,421 ms | +18,0 % |
| 8 | 1,281 ms | 1,479 ms | +15,5 % |
| 32 | 1,304 ms | 1,492 ms | +14,4 % |
| 64 | 1,408 ms | 1,534 ms | +9,0 % |
| 128 | 1,513 ms | 1,665 ms | +10,0 % |
| 255 | 1,840 ms | 1,855 ms | +0,8 % |

En la otra corrida la diferencia fue de +2,8 a +10,4 %. Dentro de `engine_threads_bench`, en
cambio, cinco motores creados por separado dan el mismo paso a menos de 3 %.

#### Lo que salió mal

**El costo de despertar a los hilos.** La primera versión del motor repartía una operación si
a cada hilo le tocaban unos 20 µs de trabajo, que es lo que yo esperaba que costara repartir.
En la primera tanda de exploración el lazo vacío costó entre 51 y 255 µs y el motor con hilos
quedó más lento que con uno en los prompts cortos: el prefill de 8 tokens, 0,66 a 0,75 veces.
Subí el mínimo a 150 µs y después, con la recta del lazo vacío, lo bajé a 75: con ese mínimo
repartir entre dos nunca pierde, porque 150 µs de trabajo repartidos son 75 más los 52 del
lazo, y con más trabajo las partes quedan cerca de las que dan el menor tiempo.

**Un lazo que dejó de estar alineado.** Para repartir por salidas escribí la capa lineal sobre
una franja, y junté su código con el de `linear_axpy` y `linear_axpy_blocked` para no
repetirlo. En la primera tanda `linear_bench` dio 15 GFLOP/s con una fila donde la entrada 9
había dado 20, y el paso de decode de un hilo, 1,52 a 1,99 ms en vez de 1,30 a 1,69. Miré el
código de máquina:

| | Dónde empieza el lazo de una fila | Mide |
|---|---|---:|
| En `main` | byte 0 de un bloque de 64 | 27 bytes |
| Con el código compartido | byte 43 | 29 bytes |

La opción `-falign-loops=64` seguía puesta. No obliga: g++ alinea solo los lazos que estima
que lo valen, y al cambiar la forma de la función dejó de alinear ese. Probé los parámetros
`align-threshold` y `align-loop-iterations` y no cambiaron nada. La solución fue dejar las dos
funciones exactamente como estaban y escribir la franja como función aparte, con los lazos
repetidos. Con eso volvieron a 19,5 a 20,5 GFLOP/s. Los lazos de la franja quedaron sin
alinear, en los bytes 51 y 44, y por eso con una fila de `qkv` tarda 26,5 µs en un hilo donde
`linear_axpy` tarda 21,2.

**La GELU cuesta según el valor.** La primera versión de `pool_bench` usaba valores entre −3
y 3 y la GELU costó 60 ns por valor, 13 veces lo que cuesta en el motor. Con valores entre −1
y 1 cuesta 4,04 ns. El benchmark conserva una medición con los valores anchos: 52 y 69 ns por
valor en las dos corridas, con mucha dispersión. `erf` tiene varios caminos según el tamaño de
su argumento. No medí cuál toman las activaciones del modelo; solo sé que su costo, 4,6 ns, es
el del camino corto.

**Un pool que despertaba a todos.** El primer pool usaba una sola `condition_variable` y
`notify_all`: un lazo de dos partes despertaba a los 15 hilos. Lo cambié por una
`condition_variable` por hilo antes de medir nada en la PC, así que no tengo números de la
diferencia.

### Conclusión

| Qué | Esperaba | Medí |
|---|---|---|
| Repartir un lazo vacío | de 10 a 50 µs | 52 µs con 2 hilos, 141 con 8 y 253 con 16 |
| Desde cuántos valores conviene repartir la GELU | entre 4 000 y 20 000 | entre 16 384 y 65 536 |
| GELU con un millón de valores | de 7 a 7,8 veces con 8 hilos; de 8,5 a 10 con 16 | 5,9 y 6,05 veces |
| Capa lineal con 256 filas y 8 hilos | de 6 a 7,5 veces, de 150 a 190 GFLOP/s | de 5,8 a 6,2 veces y de 143 a 150 GFLOP/s; `proj`, 3,8 veces y 94 |
| 16 hilos frente a 8, en la capa lineal | hasta 20 % más rápido | entre 5 y 17 % más lento |
| Por salidas frente a por filas, con 256 filas | de 0 a 15 % más rápido | tarda entre 14 y 56 % más, con 8 hilos |
| Por salidas con 4 y 16 filas | mucho más rápido que por filas | con 4 filas pierde contra un hilo; con 16, igual o peor que por filas |
| Capa lineal con una fila | de 0,5 a 1,5 veces, peor con 16 hilos | de 0,02 a 0,31 veces, peor con 16 |
| Prefill de 256 tokens con 8 hilos | de 3 a 6 veces, de 30 a 65 ms | 4,7 veces, 40,4 ms; con 16 hilos, 5,5 veces y 34,5 ms |
| Paso de decode, con el mejor número de hilos | de 0,9 a 1,4 veces | 1,0: lo mejor es un hilo |
| Paso de decode con 16 hilos | más lento que con uno | repartiendo siempre, entre 4,9 y 6,3 veces más lento |
| El salto del tiempo por capa, con hilos | sigue en 16 MB | no se pudo ver |
| Memoria | de 10 a 14 GB/s con un hilo, de 20 a 28 con 8 | 17,1 y 28,4; el máximo, 28,8, con 4 |
| Los mismos bits con cualquier cantidad de hilos | Sí | Sí, en todas las mediciones |

- **Los hilos sirven al prefill y no al decode.** Un prompt de 256 tokens da su primer token
  en 34,5 ms con 16 hilos, 5,5 veces más rápido. Un paso de decode de una secuencia no gana
  nada con ninguna cantidad de hilos: el motor con hilos lo hace en uno.
- **El motivo no es el que yo creía.** En la entrada 9 dije que al decode lo limitaba traer los
  pesos de la memoria. Eso sigue siendo cierto para un hilo, pero lo que impide repartirlo es
  otra cosa: cada operación de un paso dura entre 6 y 41 µs y despertar a un solo hilo más
  cuesta 52.
- **El costo de repartir es fijo y grande.** Entre 52 y 253 µs por operación, sin importar el
  trabajo. Por eso el tamaño manda: con 8 hilos la capa lineal gana 6,2 veces con 256 filas,
  3,6 con 64 y 1,8 con 16.
- **Más hilos que núcleos no ayuda a las capas lineales.** Con 16 hilos sobre 8 núcleos van
  entre 5 y 17 % más lento que con 8. La atención sí gana, 15 %, y la GELU 5 %.
- **El falso compartido se mide.** Con las mismas cuentas, que dos hilos escriban en la misma
  línea de caché deja a la capa de 256 salidas en 0,54 veces la velocidad de un hilo con 2
  hilos, contra 1,58 cuando no la comparten: tres veces de diferencia. En las capas de 768 y
  1 024 salidas casi no se nota, porque la línea compartida es una parte más chica de cada
  franja.
- **Los 48 ms del prefill que no estaban en ninguna operación se reparten.** Con 8 hilos el
  prefill entero tarda 40,4 ms: si esos 48 ms fueran trabajo de un solo hilo no podría bajar
  de 48. Están dentro de las operaciones que se reparten. Sigo sin saber qué son.

En qué me equivoqué:

- **Despertar un hilo cuesta 5 veces lo que supuse.** Esperaba de 10 a 50 µs y son de 52 a
  253. El contenedor corre dentro de una máquina virtual; no medí cuánto de ese costo es de
  ella.
- **Repartir por salidas es peor, no mejor.** Supuse que la franja de cada hilo, al entrar en
  su L2, lo haría más rápido. Sin falso compartido pierde igual: tarda entre 14 y 56 % más.
  Con 2 hilos las capas de 768 y 1 024 salidas ganan solo 1,05 y 1,15 veces, y no sé por qué.
- **Los dos hilos de un núcleo no suman en las capas lineales.** Esperaba hasta 20 % más y
  restan.
- **Compartir código entre funciones cambió su velocidad.** No preví que juntar cuatro
  funciones en una dejara 25 % más lenta a una de ellas, con la opción de alineación puesta.
- **El experimento de las capas no respondió su pregunta.** Quería ver si con hilos se movía
  el salto de los 16 MB. Repartir cada capa cuesta entre 0,3 y 0,8 ms y lo que quería ver son
  0,13 ms por capa. Con 2 y 4 hilos la capa cuesta lo mismo dentro y fuera de la caché, 0,43
  contra 0,39 y 0,57 contra 0,57 ms: es compatible con que repartidos los pesos llegan a
  tiempo, pero no lo prueba.

Qué significa para el proyecto:

- **`CPU-mt` queda definido así:** el prefill con 8 o 16 hilos y el decode con uno. En el
  decode de una secuencia, la GPU se compara contra un hilo.
- **El servidor sí puede usar los hilos en el decode.** Un paso con 16 peticiones son 16 filas
  por operación, y ahí la capa lineal ya gana 1,8 veces; con 64, 3,6. Es una previsión: se
  mide con el servidor.
- **Hay un paso de optimización a la vista:** que los hilos esperen girando un momento antes
  de dormirse. Dentro de un prefill las operaciones vienen una tras otra y cada una paga el
  despertar entero. No lo hice en este PR, que deja la versión con `condition_variable` como
  línea base.
- **`-falign-loops=64` no alcanza.** Cada vez que se toca un kernel hay que volver a correr
  `linear_bench` y mirar dónde quedaron sus lazos.
- **El decode de un hilo no se compara entre dos ejecutables** con menos de 20 % de
  diferencia. Las comparaciones de esta entrada son todas dentro del mismo proceso.

Límites:

- Una sola máquina, y dentro de una máquina virtual. El costo de despertar a un hilo puede ser
  muy distinto en otra.
- Los hilos no están fijados a un núcleo.
- No sé por qué el paso de decode de un hilo cambia hasta 18 % de un ejecutable a otro. Mi
  sospecha, sin comprobar, es dónde quedan los pesos en la memoria de cada proceso.
- El mínimo de 75 µs sale de la recta del lazo vacío de esta máquina.
- La capa lineal por salidas se midió con sus lazos sin alinear.
- El modelo es chico: con 256 filas una operación dura entre 1 y 6 ms. Los modelos grandes
  del enunciado tienen operaciones cientos de veces más largas y ahí el costo de repartir no
  pesa.

### Siguiente

- Los kernels de GPU ingenuos, medidos contra `cpu_seq`, `cpu_opt` y este `CPU-mt`.
- Los modelos grandes con pesos al azar: ahí se ve cuánto dan los hilos cuando repartir no
  cuesta nada frente al trabajo.
- Si hace falta un `CPU-mt` más fuerte en tamaños chicos: hilos que esperan girando antes de
  dormirse, medido contra esta versión.
- El decode en lote, cuando exista el servidor.

## 11. Los primeros kernels de GPU: desde cuántas filas conviene cada uno

- **Fecha:** 2026-12-15
- **Benchmark:** `gpu_kernels_bench`
- **Máquina:** `rtx3060ti`
- **Datos:** [`results/rtx3060ti/gpu_kernels.csv`](../results/rtx3060ti/gpu_kernels.csv), y
  los de control en [`gpu_kernels_control/`](../results/rtx3060ti/gpu_kernels_control)
- **Figuras:** [`gpu_kernels_linear_fc1.png`](../results/rtx3060ti/gpu_kernels_linear_fc1.png),
  [`gpu_kernels_layer_norm.png`](../results/rtx3060ti/gpu_kernels_layer_norm.png),
  [`gpu_kernels_gelu.png`](../results/rtx3060ti/gpu_kernels_gelu.png),
  [`gpu_kernels_outputs.png`](../results/rtx3060ti/gpu_kernels_outputs.png),
  [`gpu_kernels_inputs.png`](../results/rtx3060ti/gpu_kernels_inputs.png) y
  [`gpu_kernels_batch.png`](../results/rtx3060ti/gpu_kernels_batch.png)

### Pregunta

¿Cuánto tarda cada operación simple del modelo en su primera versión correcta para la GPU? Son
los embeddings, el LayerNorm, la convolución, la capa lineal, la GELU y la suma. ¿Desde cuántas
filas le gana cada una a la CPU: a un hilo, a la forma rápida de las capas lineales y a 8
hilos? ¿Y qué queda de esa ventaja si la entrada tiene que subir a la GPU y la salida bajar?

Es la versión `GPU-naive` que pide el enunciado: contra ella se mide después cada optimización.
Quedan para el PR siguiente la atención y el KV cache.

### Qué esperaba

Escrito antes de ejecutar ningún kernel en la GPU. Lo que sé de la tarjeta: 38 multiprocesadores
con lugar para 1 536 hilos cada uno, 58 368 a la vez; 448 GB por segundo de memoria y unos
16 TFLOP/s nominales. De la entrada 1: lanzar un kernel vacío cuesta 8,5 µs, un kernel de una
operación por elemento tarda lo mismo que uno vacío hasta 131 072 elementos, y cada copia entre
el host y la GPU cuesta unos 26 µs fijos más lo que tarden sus bytes a 8,7 GB por segundo. Los
tiempos de CPU son los de las entradas 7, 9 y 10.

En esta versión cada salida tiene su hilo de GPU, que hace solo su cuenta leyendo todo de la
memoria global. El LayerNorm es la excepción: tiene un hilo por fila.

- **Embeddings y suma,** un hilo por elemento y como mucho 65 536 elementos: entre 8,5 y 10 µs
  con cualquier cantidad de filas, el costo de lanzar. La CPU tarda entre 0,02 y 9,6 µs. Espero
  que la GPU no gane en ningún tamaño de este modelo, y que con 256 filas quede cerca del
  empate.
- **Convolución,** un hilo por salida con 4 productos: también entre 8,5 y 10 µs. La CPU tarda
  4,0 µs con 16 filas y 15,9 con 64: el cruce debería estar entre 16 y 64 filas, y con 256 la
  GPU sería entre 6 y 7,5 veces más rápida.
- **GELU,** un hilo por valor: entre 8,5 y 10 µs hasta 64 filas y entre 10 y 15 con 256, que
  son 262 144 valores y `erff` cuesta más que una suma. La CPU tarda 4,7 µs con una fila y 20
  con 4: cruce entre 1 y 4 filas. Con 256 filas, entre 110 y 170 veces más rápida que un hilo
  (1 689 µs) y entre 30 y 47 que 8 hilos (474 µs).
- **LayerNorm,** un hilo por fila que recorre sus 256 valores tres veces, uno tras otro. Un
  hilo de GPU es mucho más lento que uno de CPU: no reordena instrucciones y cada lectura de
  memoria le cuesta decenas de ciclos. Son 1 280 lecturas en serie; supongo entre 5 y 25 ns por
  lectura, de 6 a 32 µs, más el lanzamiento: entre 15 y 40 µs, lo mismo con una fila que con
  256, porque cada fila tiene su hilo y corren todos a la vez. La CPU tarda 0,42 µs con una
  fila y 106 con 256. Espero que con una fila la GPU sea entre 35 y 95 veces más lenta, que el
  cruce esté entre 64 y 256 filas y que con 256 gane entre 2,7 y 7 veces.
- **Capa lineal con una fila,** la del decode. Cada hilo hace en serie los productos de su
  salida: 256, o 1 024 en `fc2`. Espero entre 11 y 17 µs en `qkv`, `proj`, `fc1` y los logits,
  y entre 17 y 40 en `fc2`. La forma rápida de CPU tarda 6,3 µs en `proj`, 19,9 en `qkv`, 26,3
  en `fc1` y 25,4 en `fc2`: cerca del empate, con la GPU ganando hasta 2,4 veces en `fc1` y
  perdiendo en `proj`. Contra la forma directa, `cpu_seq`, entre 2,5 y 15 veces más rápida.
- **Capa lineal con 256 filas.** Entre 150 y 500 GFLOP/s, del 1 al 3 % de lo nominal de la
  tarjeta: cada producto lee sus dos operandos de la memoria global, y los 32 hilos de un warp
  leen 32 filas distintas de la matriz, que no están juntas. Para las capas de 67 millones de
  productos (`fc1`, `fc2` y los logits) son entre 0,27 y 0,9 ms. Contra los 8 hilos de CPU, que
  tardan 0,89 ms y dan 150 GFLOP/s, entre 1 y 3,3 veces; contra la forma rápida en un hilo
  (5,4 ms), entre 6 y 20; contra `cpu_seq` (42,6 ms), entre 47 y 160.
- **La forma de la curva de la capa lineal.** Casi plana hasta 16 filas, mientras todos los
  hilos entran a la vez en la tarjeta (57 filas de `fc1`), y proporcional a las filas desde 64.
  El cruce contra `CPU-mt`, entre 1 y 4 filas en todas las capas lineales.
- **Contando las copias,** con los pesos ya en la GPU, la entrada subiendo y la salida bajando:
  embeddings, suma, convolución y LayerNorm no ganan en ningún tamaño. La GELU gana desde 64
  filas, y con 256 solo entre 1,3 y 2 veces contra 8 hilos: copiar los 2 MB cuesta unos 290 µs
  y calcular, 12. Las capas lineales grandes cruzan entre 4 y 16 filas y `proj` entre 16 y 64.
  Con 256 filas `fc1` tardaría entre 0,47 y 1,1 ms contra los 0,89 de la CPU con 8 hilos: un
  empate.
- **Los resultados.** Embeddings y suma hacen una sola suma por elemento: idénticos a la CPU
  bit a bit. En las demás `nvcc` funde cada multiplicación con la suma que le sigue en una sola
  instrucción (FMA), que redondea una vez y no dos, y `erff` es otra implementación que la de
  la CPU: espero diferencias menores que 10⁻⁵ en las capas lineales, el LayerNorm y la
  convolución, y que 10⁻⁶ en la GELU, siempre dentro de la cota que la prueba calcula para
  cada salida.
- **Lo que sumarían en el modelo.** Un paso de decode usa 75 veces estas operaciones: solo
  lanzarlas son 0,64 ms. Sumando lo de arriba espero entre 1,0 y 1,6 ms, más que los 0,77 ms
  que suman las mismas operaciones con `cpu_opt`: armado con estos kernels, un paso de decode
  de una secuencia perdería contra un hilo de CPU. En un prefill de 256 tokens sumarían entre
  5,5 y 17 ms, contra unos 21 de la CPU con 8 hilos.

**Agregado después de la primera tanda de exploración** y antes de medirlo. La capa lineal con
una fila tardó 37 µs y no los 11 a 17 que esperaba, lo mismo con 256 salidas que con 1 024, y
140 µs en `fc2`, que tiene 1 024 entradas. Para entender por qué agregué una medición: `fc2`
con una fila y solo sus primeras 1, 2, 4... 256 salidas. Cada hilo hace siempre los mismos
1 024 productos, uno tras otro; cambia cuántos hilos leen a la vez, cada uno su fila de la
matriz.

- Si lo que cuesta es que los 32 hilos de un warp lean 32 lugares separados de la memoria, con
  una sola salida tiene que tardar mucho menos: espero entre 20 y 35 µs, porque el hilo solo
  del LayerNorm hizo 768 pasos en 20 µs. Que suba hasta unos 140 µs con 32 salidas, un warp
  lleno, y que de 32 a 256 no cambie.
- Si con una salida también tarda 140 µs, la explicación es otra: que cada producto espera al
  anterior, lean lo que lean los demás hilos.

**Agregado después de la segunda tanda de exploración** y antes de medirlo. El barrido de
salidas no dio ninguna de mis dos respuestas: un hilo solo tardó 22 µs, un warp lleno 40 y no
140, y de 32 a 256 salidas siguió subiendo hasta 140. Lo que parece costar es cada hilo que
lee por su cuenta, unos 0,4 ns por hilo y por producto, esté en el warp que esté. Si es así,
lo que importa es en cuántos lugares separados de la memoria leen los 32 hilos de un warp, y
eso se puede cambiar sin tocar el kernel: `fc1` con las 256 filas y las 1 024 salidas, pero
leyendo solo las primeras 1, 2, 4... 256 entradas, con la matriz tomada como de 1 024 por esas
entradas. Con 16 entradas las filas que leen dos hilos vecinos están a 64 bytes y no a 1 024.

- Con 256 entradas ya lo medí: 939 µs para 67 millones de productos, 14 ps por producto.
- Si lo que se paga son las líneas de memoria distintas que toca un warp, que supongo de 128
  bytes: con 32 entradas o más cada hilo sigue en su línea y el producto cuesta lo mismo,
  entre 13 y 16 ps; con 16 entradas, la mitad, y el kernel entero entre 25 y 38 µs; con 8, la
  cuarta parte, y el kernel queda en lo que cuesta lanzarlo, entre 8 y 12 µs.
- Si con 16 y con 8 entradas el producto sigue costando 14 ps (59 y 29 µs), las líneas no son
  lo que se paga, o son más chicas que lo que supuse y este barrido no las ve.

**Agregado después de la tercera tanda de exploración** y antes de medirlo. El mismo kernel,
`fc1` con 256 filas, midió 939 µs cuando el arnés lo lanzó de a cuatro seguidos y 2 059
cuando lo lanzó de a uno. Repetí el benchmark con corridas de distinta duración mientras
muestreaba el reloj de la tarjeta con `nvidia-smi`: en reposo está a 210 MHz, con
lanzamientos sueltos a 1 680, con corridas de 2 ms entre 405 y 1 785, y con corridas de 20 ms
entre 1 980 y 2 010, de un máximo de 2 130. El controlador baja el reloj cuando la tarjeta
tiene poco trabajo. Para dejarlo medido agregué un barrido: `fc2` con una fila y `fc1` con
256, con corridas de al menos 0,125, 0,5, 2, 8, 32 y 128 ms de lanzamientos seguidos, cada
medición después de 200 ms de reposo.

- Espero que el tiempo por lanzamiento baje al alargar la corrida y se aplane desde 8 o 32 ms
  en lo que midieron con corridas de 20 ms: 140,7 y 950 µs.
- Con un lanzamiento por corrida, 1,19 veces más, la razón entre 1 995 y 1 680 MHz: unos 167
  y 1 130 µs.
- Con corridas de 2 ms, cualquier valor entre 1,2 y 3,3 veces más, y distinto de una tanda a
  otra.

**Agregado después de la cuarta y la quinta tanda de exploración.** Con 200 ms de reposo el
barrido de duración no mostró nada: un lanzamiento por corrida tardó entre 1 y 5 % más. Con
2 s de reposo mostró mucho más de lo que esperaba: hasta 9,5 veces más, lo que va de 210 a
1 995 MHz, y la tarjeta tardó unos 250 ms de trabajo seguido en volver a su reloj máximo.
Cambié dos cosas antes de la tanda definitiva. El barrido descansa 2 s antes de cada medición.
Y el arnés, antes de medir cualquier cosa en la GPU, la hace trabajar 500 ms y después usa
corridas de 20 ms; el barrido es lo único que se mide sin ese trabajo previo. Lo que espero
de la tanda definitiva es entonces lo que ya vi: con corridas de hasta 8 ms, entre 5 y 9,5
veces más lento; con 32 ms, una mezcla; con 128 ms, los 141 y 950 µs de la tarjeta a pleno. Y
que todo lo demás, medido con el trabajo previo, repita los tiempos de las exploraciones que
salieron con el reloj alto.

### Qué se compara

Cada operación con 1, 4, 16, 64 y 256 filas, sobre los pesos de la primera capa del modelo
entrenado y los mismos datos que usa `kernels_bench`:

| Variante | Qué mide |
|---|---|
| `cpu_seq` | La operación en un hilo de CPU, en su forma directa |
| `cpu_opt` | Solo en las capas lineales: la forma rápida de la entrada 9, en un hilo |
| `cpu_mt` | Las capas lineales, el LayerNorm y la GELU repartidos entre 8 hilos, repartiendo siempre, como en la entrada 10 |
| `gpu_naive` | Solo el kernel: los datos ya están en la GPU y el resultado se queda ahí |
| `gpu_naive_e2e` | De extremo a extremo: la entrada sube desde el host, corre el kernel y la salida baja |

«La mejor CPU» de cada tamaño es la más rápida de las tres primeras. Es lo que hace el motor
`CPU-mt` de la entrada 10, que reparte entre hilos solo cuando conviene.

Cómo es cada kernel, en [`gpu_kernels.cu`](../src/engine/gpu_kernels.cu):

| Operación | Hilos de GPU | Qué hace cada hilo |
|---|---|---|
| Embeddings | Uno por elemento | Suma el valor del token y el de la posición |
| LayerNorm | Uno por fila | Recorre la fila tres veces: la media, la varianza y la salida |
| Convolución | Uno por salida | El bias más 4 productos; las filas anteriores a la primera las lee del historial |
| Capa lineal | Uno por salida | Los productos de su fila de la matriz, uno tras otro. La matriz va como en `cpu_seq` y en `nn.Linear`: una fila por salida |
| GELU | Uno por valor | Lee de un arreglo y escribe en otro |
| Suma | Uno por valor | `y += x` |

Fijo en todos: bloques de 256 hilos, todo se lee de la memoria global, FP32, `nvcc` con sus
opciones por defecto (funde cada multiplicación con la suma que le sigue), los pesos siempre en
la GPU, memoria del host paginable y `cudaMemcpy` síncrono.

Tres mediciones más, las tres con el kernel de la capa lineal sin tocar:

- **`gpu_naive_outputs`:** `fc2` con una fila y solo sus primeras 1, 2, 4... 256 salidas. Cada
  hilo hace 1 024 productos; cambia cuántos hilos hay.
- **`gpu_naive_inputs`:** `fc1` con 256 filas y 1 024 salidas, leyendo solo las primeras 1, 2,
  4... 256 entradas. Cambia a qué distancia quedan en la memoria las filas de la matriz que
  leen dos hilos vecinos.
- **`gpu_naive_batch`:** `fc2` con una fila y `fc1` con 256, tras 2 s de reposo de la tarjeta
  y sin el trabajo previo que hace el arnés, con corridas de al menos 0,125, 0,5, 2, 8, 32 y
  128 ms de lanzamientos seguidos.

### Cómo se midió

Mediana de 20 corridas tras 3 de calentamiento. La CPU, con `std::chrono::steady_clock` y
corridas de al menos 2 ms. La GPU, con eventos CUDA. Desde esta entrada, antes de cada
medición de GPU la tarjeta trabaja 500 ms, y cada corrida dura al menos 20 ms de lanzamientos
seguidos; el motivo está en «El reloj de la tarjeta». El barrido `gpu_naive_batch` es lo único
que se mide sin eso.

Son dos corridas completas con la máquina en reposo y se versiona la segunda. En la misma
corrida el benchmark comprueba que cada salida de la GPU dista de la de CPU menos de 10⁻⁵ del
mayor valor de esa salida, que los embeddings y la suma son idénticos, y que `cpu_opt` y
`cpu_mt` dan lo mismo que `cpu_seq`, valor por valor.

```
./build-cuda/gpu_kernels_bench --csv results/rtx3060ti/gpu_kernels.csv
```

En la misma tanda se corrieron, sin cambios en su código, `launch_overhead_bench` de la
entrada 1 y `kernels_threads_bench` de la entrada 10. Sus datos están en
`results/rtx3060ti/gpu_kernels_control/`.

Antes hubo cinco tandas de exploración, que no se versionan; cuento qué mostraron en «Lo que
salió mal». En una de ellas y en la tanda definitiva se muestreó el reloj de la tarjeta con
`nvidia-smi` desde Windows, cada 50 y cada 200 ms. Esas muestras tampoco se versionan.

Antes de la tanda definitiva se comprobó dos veces que no hubiera ningún juego abierto y que
la máquina estuviera en reposo: 1 % de CPU en promedio, con picos de hasta 5 %, y la GPU en
0 %.

### Resultado

#### Los resultados de la GPU frente a los de la CPU

`gpu_kernels_test` compara cada kernel con su versión de CPU sobre valores al azar. En la
emulación exige los mismos bits, y los da. En la GPU cada salida tiene su tolerancia, que
sale de cuántos redondeos distintos caben en su cuenta. Para la capa lineal es
2 (n + 1) · 2⁻²⁴ por la suma de los valores absolutos de sus n productos y su bias: la cota de
un producto escalar calculado de dos formas distintas. Las de las otras operaciones están
explicadas en la prueba.

| Operación | Valores comparados | Mayor diferencia con la CPU | Parte de su tolerancia |
|---|---:|---:|---:|
| Embeddings | 975 | 0 | idénticos |
| Suma | 1 521 | 0 | idénticos |
| LayerNorm | 26 832 | 4,8 · 10⁻⁷ | 21 % |
| Capa lineal | 6 396 | 9,5 · 10⁻⁷ | 14 % |
| Convolución | 3 498 | 2,4 · 10⁻⁷ | 49 % |
| GELU | 3 042 | 2,4 · 10⁻⁷ | 23 % |

Con los datos del modelo, en el benchmark, la mayor diferencia fue de 5,7 · 10⁻⁶, en los
logits, que llegan a valer 25,9; en `fc2`, 9,5 · 10⁻⁷ sobre valores de hasta 6,9; en las
demás operaciones, 7,2 · 10⁻⁷ o menos. `compute-sanitizer` no encontró errores de memoria en
ninguna de las tres pruebas de GPU.

#### Solo el kernel

Tiempo del kernel, en microsegundos, con los datos ya en la GPU:

| Operación | 1 fila | 4 | 16 | 64 | 256 |
|---|---:|---:|---:|---:|---:|
| Embeddings | 7,26 | 7,36 | 7,32 | 7,36 | 7,31 |
| Suma | 7,23 | 7,25 | 7,25 | 7,25 | 7,33 |
| Convolución | 7,30 | 7,36 | 7,29 | 7,32 | 7,42 |
| GELU | 7,23 | 7,29 | 7,27 | 7,30 | 7,33 |
| LayerNorm | 16,3 | 19,3 | 29,4 | 48,9 | 168,7 |
| `proj`, de 256 a 256 | 37,5 | 37,6 | 37,7 | 72,8 | 247,9 |
| `qkv`, de 256 a 768 | 37,2 | 37,4 | 72,0 | 211,0 | 738,0 |
| `fc1`, de 256 a 1 024 | 37,5 | 37,6 | 72,6 | 248,2 | 957,1 |
| Logits, de 256 a 1 024 | 37,2 | 37,3 | 72,1 | 248,0 | 950,8 |
| `fc2`, de 1 024 a 256 | 140,7 | 141,4 | 142,0 | 282,3 | 982,9 |

La mejor CPU con las mismas filas, en microsegundos. Las que llevan asterisco son con 8 hilos;
las demás, con uno:

| Operación | 1 fila | 4 | 16 | 64 | 256 |
|---|---:|---:|---:|---:|---:|
| Embeddings | 0,03 | 0,11 | 0,48 | 2,00 | 9,94 |
| Suma | 0,02 | 0,09 | 0,37 | 1,54 | 6,27 |
| Convolución | 0,27 | 1,06 | 4,12 | 16,7 | 66,2 |
| GELU | 4,78 | 20,6 | 86,0 | 230,7* | 479,8* |
| LayerNorm | 0,43 | 1,70 | 6,82 | 27,0 | 107,8 |
| `proj` | 6,40 | 21,4 | 86,9 | 215,2* | 362,7* |
| `qkv` | 20,3 | 64,1 | 163,0* | 336,2* | 714,0* |
| `fc1` | 26,8 | 86,3 | 187,1* | 370,7* | 918,5* |
| Logits | 26,9 | 86,6 | 186,6* | 378,1* | 907,9* |
| `fc2` | 25,9 | 85,4 | 203,4* | 372,6* | 899,5* |

Cuántas veces más rápido que esa CPU es el kernel de GPU. Por debajo de 1 gana la CPU:

| Operación | 1 fila | 4 | 16 | 64 | 256 |
|---|---:|---:|---:|---:|---:|
| Embeddings | 0,00 | 0,02 | 0,07 | 0,27 | 1,36 |
| Suma | 0,00 | 0,01 | 0,05 | 0,21 | 0,86 |
| Convolución | 0,04 | 0,14 | 0,57 | 2,28 | 8,92 |
| GELU | 0,66 | 2,83 | 11,8 | 31,6 | 65,4 |
| LayerNorm | 0,03 | 0,09 | 0,23 | 0,55 | 0,64 |
| `proj` | 0,17 | 0,57 | 2,30 | 2,96 | 1,46 |
| `qkv` | 0,55 | 1,72 | 2,26 | 1,59 | 0,97 |
| `fc1` | 0,71 | 2,30 | 2,58 | 1,49 | 0,96 |
| Logits | 0,72 | 2,32 | 2,59 | 1,52 | 0,95 |
| `fc2` | 0,18 | 0,60 | 1,43 | 1,32 | 0,92 |

En la otra corrida cada operación gana y pierde con las mismas filas, y con 256 filas las
capas lineales quedan entre 0,92 y 0,97 veces, salvo `proj`, con 1,45.

Las capas lineales con 256 filas, en GFLOP/s:

| Capa | `cpu_seq` | `cpu_opt` | `cpu_mt`, 8 hilos | `gpu_naive` |
|---|---:|---:|---:|---:|
| `qkv` | 3,10 | 24,7 | 141,0 | 136,4 |
| `proj` | 3,10 | 24,6 | 92,5 | 135,3 |
| `fc1` | 3,11 | 24,3 | 146,1 | 140,2 |
| `fc2` | 2,82 | 24,6 | 149,2 | 136,6 |
| Logits | 3,10 | 24,3 | 147,8 | 141,2 |

`fc1` en la GPU da 14,0 GFLOP/s con una fila, 55,8 con 4, 115,5 con 16, 135,2 con 64 y 140,2
con 256: desde 64 filas casi no rinde más por tener más trabajo.

![Tiempo de la capa lineal de 256 a 1024 en CPU y en su primera versión de GPU, con y sin copias](../results/rtx3060ti/gpu_kernels_linear_fc1.png)

Los dos ejes son logarítmicos. El kernel de GPU tarda lo mismo con 1 fila que con 4, cruza a
la forma rápida de CPU entre 1 y 4 filas y queda por debajo de las dos CPU hasta 64. Con 256
filas la GPU y los 8 hilos se juntan, y la GPU con sus copias queda un 30 % más arriba.

![Tiempo del LayerNorm en CPU y en su primera versión de GPU, con un hilo de GPU por fila](../results/rtx3060ti/gpu_kernels_layer_norm.png)

El LayerNorm de GPU queda por encima de un hilo de CPU en todos los tamaños. No es plano:
tarda 10 veces más con 256 filas que con una.

![Tiempo de la GELU en CPU y en su primera versión de GPU, con y sin copias](../results/rtx3060ti/gpu_kernels_gelu.png)

La GELU es el caso contrario: el kernel tarda lo mismo con 1 024 valores que con 262 144.

#### Contando las copias

Tiempo de extremo a extremo, en microsegundos: sube la entrada, corre el kernel y baja la
salida.

| Operación | 1 fila | 4 | 16 | 64 | 256 |
|---|---:|---:|---:|---:|---:|
| Embeddings | 63,7 | 63,2 | 66,0 | 68,7 | 84,4 |
| Suma | 92,0 | 94,8 | 94,7 | 101,0 | 184,4 |
| Convolución | 93,2 | 85,5 | 90,8 | 102,2 | 134,9 |
| GELU | 65,2 | 59,0 | 67,6 | 136,0 | 299,0 |
| LayerNorm | 81,0 | 81,2 | 93,7 | 121,0 | 316,5 |
| `proj` | 100,2 | 100,2 | 101,5 | 146,9 | 401,0 |
| `qkv` | 100,0 | 101,0 | 141,5 | 308,5 | 961,9 |
| `fc1` | 100,3 | 101,0 | 143,5 | 356,1 | 1 214,7 |
| Logits | 99,9 | 101,0 | 143,3 | 353,1 | 1 207,6 |
| `fc2` | 205,1 | 206,1 | 211,6 | 417,2 | 1 221,6 |

Cuántas veces más rápido que la mejor CPU:

| Operación | 1 fila | 4 | 16 | 64 | 256 |
|---|---:|---:|---:|---:|---:|
| Embeddings | 0,00 | 0,00 | 0,01 | 0,03 | 0,12 |
| Suma | 0,00 | 0,00 | 0,00 | 0,02 | 0,03 |
| Convolución | 0,00 | 0,01 | 0,05 | 0,16 | 0,49 |
| GELU | 0,07 | 0,35 | 1,27 | 1,70 | 1,60 |
| LayerNorm | 0,01 | 0,02 | 0,07 | 0,22 | 0,34 |
| `proj` | 0,06 | 0,21 | 0,86 | 1,47 | 0,90 |
| `qkv` | 0,20 | 0,63 | 1,15 | 1,09 | 0,74 |
| `fc1` | 0,27 | 0,86 | 1,30 | 1,04 | 0,76 |
| Logits | 0,27 | 0,86 | 1,30 | 1,07 | 0,75 |
| `fc2` | 0,13 | 0,41 | 0,96 | 0,89 | 0,74 |

Con una fila, las operaciones que copian una vez en cada sentido tardan entre 56 y 65 µs más
que su kernel: unos 30 µs por copia. Con 256 filas la diferencia es de 257 µs en `fc1`
(256 KB de subida y 1 MB de bajada), de 292 µs en la GELU (1 MB en cada sentido) y de 148 µs
en el LayerNorm (256 KB en cada sentido).

#### Por qué una capa lineal de una fila tarda 37 µs

Con una fila la capa tarda lo mismo con 256 salidas que con 768 o con 1 024: entre 37,2 y
37,5 µs. Con 1 024 entradas, 140,7. No depende de cuántos hilos hay sino de cuántos productos
hace cada uno: 0,134 µs por producto.

`fc2` con una fila y solo sus primeras salidas. Cada hilo hace 1 024 productos:

| Salidas | Tiempo | Por producto de cada hilo |
|---:|---:|---:|
| 1 | 22,40 µs | 21,9 ns |
| 2 | 22,44 µs | 21,9 ns |
| 4 | 22,66 µs | 22,1 ns |
| 8 | 23,59 µs | 23,0 ns |
| 16 | 27,15 µs | 26,5 ns |
| 32 | 41,18 µs | 40,2 ns |
| 64 | 53,00 µs | 51,8 ns |
| 128 | 76,39 µs | 74,6 ns |
| 256 | 141,73 µs | 138,4 ns |

![Tiempo en la GPU de la capa lineal de 1024 entradas con una fila, según cuántas salidas calcula](../results/rtx3060ti/gpu_kernels_outputs.png)

Un hilo solo hace un producto cada 21,9 ns. El hilo solo del LayerNorm de una fila va al mismo
ritmo: 16,3 µs para sus 768 pasos, 21,3 ns cada uno. Con más hilos el paso de todos se alarga:
de 16 a 32 hilos, que son un mismo warp, 0,86 ns por cada hilo que se agrega; de 32 a 128,
0,36; de 128 a 256, 0,50. Los 256 hilos son un solo bloque, y un bloque corre en un solo
multiprocesador de los 38.

`fc1` con 256 filas y 1 024 salidas, leyendo solo sus primeras entradas. La matriz se toma
como de 1 024 filas por esas entradas, así que las filas que leen dos hilos vecinos quedan a
4 bytes por entrada:

| Entradas | Distancia entre hilos vecinos | Tiempo | Por producto |
|---:|---:|---:|---:|
| 1 | 4 bytes | 7,91 µs | 30,2 ps |
| 2 | 8 bytes | 8,13 µs | 15,5 ps |
| 4 | 16 bytes | 8,67 µs | 8,27 ps |
| 8 | 32 bytes | 11,97 µs | 5,71 ps |
| 16 | 64 bytes | 33,33 µs | 7,95 ps |
| 32 | 128 bytes | 121,4 µs | 14,47 ps |
| 64 | 256 bytes | 240,5 µs | 14,33 ps |
| 128 | 512 bytes | 478,7 µs | 14,27 ps |
| 256 | 1 024 bytes | 963,4 µs | 14,36 ps |

![Tiempo en la GPU de la capa lineal de 256 filas y 1024 salidas, según cuántas entradas lee cada hilo](../results/rtx3060ti/gpu_kernels_inputs.png)

Desde 32 entradas el producto cuesta lo mismo, entre 14,3 y 14,5 ps, y el tiempo crece en
proporción a las entradas. Con 16 cuesta 7,95 ps, el 55 %. Con 8 o menos el kernel está cerca
de los 7,3 µs que cuesta lanzarlo y el tiempo por producto ya no dice nada del producto.

Los dos barridos dan el mismo número por caminos distintos. 14,3 ps por producto en toda la
tarjeta son 0,54 ns por producto en cada uno de sus 38 multiprocesadores; en el barrido de
salidas, cada hilo que se agrega a un multiprocesador le suma entre 0,36 y 0,50 ns a cada
paso.

#### El LayerNorm

Tiene un hilo por fila, así que 256 filas son 256 hilos: un bloque, en un multiprocesador. Los
otros 37 no trabajan. Con una fila da un paso cada 21,3 ns; con 256, cada 220 ns. Por eso
tarda 16,3 µs con una fila y 168,7 con 256, contra los 107,8 de un hilo de CPU.

#### El reloj de la tarjeta

Lo que mostró `nvidia-smi` mientras corría el benchmark:

| Qué hacía la tarjeta | Estado | Reloj |
|---|---|---:|
| Nada | P8 | 210 MHz |
| Lanzamientos de a uno, esperando cada uno | P2 | 1 680 MHz |
| Corridas de 2 ms | de P8 a P2 | de 405 a 1 995 MHz, casi siempre 1 680 o menos |
| Corridas de 20 ms | P2 | de 1 980 a 2 010 MHz |

El máximo que informa es 2 130 MHz. Arriba, antes de medir, anoté 1 785 como el mayor reloj
con corridas de 2 ms; al contar todas las muestras hubo algunas en 1 995. En la tanda
definitiva, mientras corría `gpu_kernels_bench`, la mediana de las muestras fue 1 980 MHz y el
máximo 2 010; el 68 % quedó en 1 950 o más (72 % en la otra corrida), y el resto son los
ratos en que el benchmark mide la CPU, copia o descansa. La tarjeta llegó a 77 °C.

Los mismos dos kernels tras 2 s de reposo, sin el trabajo previo del arnés. «Veces» es contra
lo que tardan en la medición principal, 140,7 y 957,1 µs:

| Corrida de al menos | `fc2`, 1 fila: lanzamientos | Mediana | Veces | `fc1`, 256 filas: lanzamientos | Mediana | Veces |
|---:|---:|---:|---:|---:|---:|---:|
| 0,125 ms | 1 | 694 µs | 4,93 | 1 | 4 836 µs | 5,05 |
| 0,5 ms | 1 | 1 333 µs | 9,47 | 1 | 6 292 µs | 6,57 |
| 2 ms | 2 | 1 331 µs | 9,46 | 1 | 6 287 µs | 6,57 |
| 8 ms | 8 | 849 µs | 6,04 | 1 | 5 989 µs | 6,26 |
| 32 ms | 32 | 167,2 µs | 1,19 | 4 | 1 125,8 µs | 1,18 |
| 128 ms | 1 024 | 140,7 µs | 1,00 | 64 | 944,2 µs | 0,99 |

![Tiempo de un kernel tras 2 s de reposo de la GPU, según cuánto dura cada corrida de lanzamientos seguidos](../results/rtx3060ti/gpu_kernels_batch.png)

Las bandas de la figura son anchas porque dentro de una misma medición hay corridas lentas y
rápidas: en `fc1` con corridas de 32 ms la mediana es 1 126 µs y el tercer cuartil, 5 983. En
la otra corrida completa las filas de 0,125 a 8 ms de `fc1` dieron 3 590, 8 982, 5 714 y
8 980 µs: entre 3,8 y 9,4 veces, en otro orden. Las de 32 y 128 ms repitieron, 1 121 y
948 µs.

Las razones coinciden con relojes que aparecen en las muestras: 9,47 veces es lo que va de
210 a 1 995 MHz, 4,93 lo que va de 405, y 1,19 lo que va de 1 680.

De la tabla sale también cuánto tarda la tarjeta en salir del reloj bajo. En `fc2` con
corridas de 8 ms, la calibración y el calentamiento son unos 50 ms de trabajo y las 20
corridas medidas otros 150: todas quedaron a 6 veces o más. Con corridas de 32 ms la medición
empieza tras unos 210 ms de trabajo y casi todas sus corridas ya están a 1,19 veces. El salto
está entonces entre los 200 y los 260 ms de trabajo seguido, y llegar al reloj máximo lleva
más: por eso el arnés hace trabajar a la tarjeta 500 ms antes de calibrar.

Con el trabajo previo de 500 ms y corridas de 20 ms, que es como se midió todo lo demás, el
rango entre cuartiles de `gpu_naive` es de 0,07 % de la mediana en la fila típica y de 2,6 %
en la peor. Queda un margen que no se va: el reloj alto se mueve entre 1 980 y 2 010 MHz, y
el mismo kernel, `fc1` con 256 filas, midió 957,1 µs en la medición principal, 963,4 en el
barrido de entradas y 944,2 en la corrida de 128 ms. Son 2 % entre la menor y la mayor.

#### Los controles

`launch_overhead_bench`, el de la entrada 1, medido ahora con el arnés nuevo:

| | Entrada 1 | Ahora |
|---|---:|---:|
| Lanzar un kernel vacío | 8,47 µs | 7,09 µs |
| Kernel hasta 131 072 elementos | de 8,4 a 8,8 µs | de 7,1 a 7,3 µs |
| Kernel con 2²⁴ elementos | 488,2 µs | 483,1 µs |
| Con copias | | entre 5,8 % menos y 5,8 % más |
| `cpu_seq` hasta 2¹⁹ elementos | | entre 5 y 23 % menos |
| `cpu_seq` desde 2²⁰ | | entre 2,3 % menos y 4,6 % más |

Con las corridas largas cada lanzamiento cuesta 7,1 µs y no 8,5. Los kernels grandes miden lo
mismo, 1 % menos. Lo que no esperaba es el cambio de `cpu_seq` en los tamaños chicos: nada de
este PR toca ese lazo.

`kernels_threads_bench`, el de la entrada 10: en las 400 filas la mediana cambió 1,4 % en la
fila típica. Con un hilo, 1,2 % en la típica y 5,1 % o menos en todas salvo una, `fc2` con 4
filas, con 12,9 %. Con 8 hilos, 2,2 % en la típica y 44 % en la peor, `fc2` por salidas con
256 filas.

Los tiempos de CPU de este benchmark contra los de `kernels_opt.csv` de la entrada 9: las
capas lineales cambian 1,75 % en la fila típica y 3,1 % como mucho. Los embeddings con 4, 16
y 64 filas, que duran 2 µs o menos, tardan entre 11 y 20 % más.

#### Dispersión

Rango entre cuartiles como porcentaje de la mediana, en la fila típica y en la peor, y cuánto
cambió la mediana de una corrida completa a la otra:

| Variante | Rango típico | El peor | Entre corridas, típico | El peor |
|---|---:|---:|---:|---:|
| `cpu_seq` | 0,79 % | 12,2 % | 0,37 % | 7,1 % |
| `cpu_opt` | 0,81 % | 4,0 % | 0,58 % | 2,2 % |
| `cpu_mt` | 1,62 % | 20,8 % | 1,03 % | 4,0 % |
| `gpu_naive` | 0,07 % | 2,6 % | 0,38 % | 5,1 % |
| `gpu_naive_e2e` | 0,93 % | 6,0 % | 0,64 % | 9,6 % |
| `gpu_naive_outputs` | 0,06 % | 0,3 % | 0,04 % | 0,1 % |
| `gpu_naive_inputs` | 0,02 % | 2,8 % | 0,22 % | 1,6 % |

Los peores casos de `gpu_naive` son kernels de 7 µs, que no miden la tarjeta sino lo que
tarda el host en lanzarlos. El peor de `cpu_mt` es `fc2` con 256 filas: contra una CPU que
varía así, una diferencia de 3 a 8 % con 256 filas es un empate.

#### Lo que sumarían en el modelo

El modelo usa estas operaciones 75 veces por pasada. Sumando sus medianas, sin la atención ni
el KV cache:

| | `cpu_seq` | `cpu_opt` | La mejor CPU | `gpu_naive` |
|---|---:|---:|---:|---:|
| Prefill de 256 tokens | 817,0 ms | 111,6 ms | 22,7 ms | 20,9 ms |
| Paso de decode | 3,38 ms | 0,54 ms | 0,54 ms | 2,09 ms |

Es una cuenta, no una medición. En el paso de decode de GPU, `fc2` se lleva 0,84 ms, el 40 %;
las otras tres capas lineales de cada capa, 0,67 ms; el LayerNorm, 0,31; las 18 sumas, 0,13.
Solo lanzar los 75 kernels, a 7,1 µs, son 0,53 ms. En el prefill las capas lineales son el
84 % y el LayerNorm el 14,5 %.

#### Lo que salió mal

- **La tabla de cruces suponía una sola frontera.** El benchmark buscaba desde cuántas filas
  ganaba la GPU «de ahí en adelante», y para las capas lineales contestaba que nunca, porque
  con 256 filas pierde por poco. Ahora dice con qué filas gana.
- **El mismo kernel midió 939 y 2 059 µs.** En la tercera exploración `fc1` con 256 filas dio
  2 059 µs, con un rango entre cuartiles de 0,2 %. El arnés lo había lanzado de a uno por
  corrida, porque al calibrar un lanzamiento pasó de los 2 ms; en las dos tandas anteriores lo
  había lanzado de a cuatro. Repetí el benchmark con corridas de 0, 2 y 20 ms: con 2 ms `fc2` con
  256 filas llegó a 3 243 µs, 3,3 veces lo que mide a pleno. Ahí miré el reloj.
- **Las primeras exploraciones se midieron con corridas de 2 ms.** La mayoría de sus filas
  salió con el reloj alto y coincide con la tanda definitiva, pero no todas: el LayerNorm de
  una fila dio 19,7 µs y son 16,3.
- **El barrido de duración con 200 ms de reposo no mostró nada.** Después de trabajar un buen
  rato, la tarjeta no baja el reloj en 200 ms. Con 2 s sí.
- **Mis dos explicaciones de los 37 µs eran malas.** Ni «lo que cuesta es el warp lleno» ni
  «cada producto espera al anterior»: el costo crece con cada hilo, también más allá de un
  warp. El barrido de entradas lo agregué después de ver eso.
- **La GELU de GPU no trabaja en el lugar como la de CPU.** Medirla sola en el lugar es
  aplicarla una y otra vez sobre su propio resultado, y la entrada 10 mostró que su costo en
  CPU depende de los valores. El kernel lee de un arreglo y escribe en otro, que puede ser el
  mismo.
- **Una figura salió con rótulos encimados.** En la del reloj había dibujado como líneas
  horizontales los tiempos a pleno, y sus rótulos caían sobre una de las series. Las quité:
  los dos valores están en la tabla.

### Conclusión

| Qué | Esperaba | Medí |
|---|---|---|
| Embeddings y suma, solo el kernel | de 8,5 a 10 µs; no ganan; cerca del empate con 256 filas | de 7,2 a 7,4 µs; con 256 filas los embeddings ganan 1,36 veces y la suma pierde, 0,86 |
| Convolución | de 8,5 a 10 µs; cruce entre 16 y 64 filas; de 6 a 7,5 veces con 256 | 7,3 a 7,4 µs; pierde con 16 y gana con 64; 8,9 veces con 256 |
| GELU | hasta 10 µs con 64 filas y de 10 a 15 con 256; cruce entre 1 y 4 | 7,2 a 7,3 µs en todos los tamaños; pierde con 1 fila y gana con 4 |
| GELU con 256 filas | de 110 a 170 veces contra un hilo; de 30 a 47 contra 8 | 240 y 65 veces |
| LayerNorm | de 15 a 40 µs, igual con 1 fila que con 256 | 16,3 µs con una y 168,7 con 256 |
| LayerNorm contra la CPU | con una fila, de 35 a 95 veces más lento; cruce entre 64 y 256; con 256 gana de 2,7 a 7 veces | con una fila, 38 veces más lento; no gana nunca; con 256 queda en 0,64 |
| Capa lineal con una fila | de 11 a 17 µs; `fc2`, de 17 a 40 | de 37,2 a 37,5 µs; `fc2`, 140,7 |
| Con una fila, contra `cpu_opt` | cerca del empate; hasta 2,4 veces en `fc1` | pierde en todas: de 0,17 a 0,72 |
| Con una fila, contra `cpu_seq` | de 2,5 a 15 veces | de 1,1 a 4,6 |
| Capa lineal con 256 filas | de 150 a 500 GFLOP/s; de 0,27 a 0,9 ms las de 67 millones de productos | de 135 a 141 GFLOP/s; de 0,95 a 0,98 ms |
| Con 256 filas, contra 8 hilos | de 1 a 3,3 veces | de 0,92 a 0,97; `proj`, 1,46 |
| Con 256 filas, contra `cpu_opt` y `cpu_seq` | de 6 a 20 y de 47 a 160 veces | de 5,5 a 5,8 y de 44 a 48 |
| La forma de la curva | plana hasta 16 filas; proporcional desde 64 | plana hasta 4; con 16, el doble; de 64 a 256 crece 3,9 veces |
| Cruce de las capas lineales contra `CPU-mt` | entre 1 y 4 filas, y de ahí en adelante | `qkv`, `fc1` y los logits ganan con 4, 16 y 64 filas y pierden con 256; `fc2`, con 16 y 64; `proj`, desde 16 |
| Con copias: embeddings, suma, convolución y LayerNorm | no ganan | no ganan |
| GELU con copias | gana desde 64 filas; con 256, de 1,3 a 2 veces | gana desde 16; 1,70 con 64 y 1,60 con 256 |
| Capas lineales con copias | cruce entre 4 y 16; `proj`, entre 16 y 64 | `qkv`, `fc1` y los logits ganan solo con 16 y 64 filas, de 1,04 a 1,30 veces; `proj` solo con 64, 1,47; `fc2` nunca |
| `fc1` con 256 filas y copias | de 0,47 a 1,1 ms, un empate | 1,21 ms: 0,76 veces |
| Diferencias con la CPU | menos de 10⁻⁵, y de 10⁻⁶ en la GELU; embeddings y suma idénticos | 5,7 · 10⁻⁶ como mucho, y 2,4 · 10⁻⁷ en la GELU; idénticos |
| Suma de un paso de decode | de 1,0 a 1,6 ms, contra 0,77 de `cpu_opt` | 2,09 ms contra 0,54 |
| Suma de un prefill de 256 | de 5,5 a 17 ms, contra 21 de 8 hilos | 20,9 ms contra 22,7 |
| `fc2` con una salida | de 20 a 35 µs | 22,4 µs |
| `fc2` con 32 salidas, y de 32 a 256 | unos 140 µs, y sin cambio | 41,2 µs, y sube hasta 141,7 |
| `fc1` leyendo 32 entradas o más | de 13 a 16 ps por producto | de 14,3 a 14,5 |
| `fc1` leyendo 16 y 8 entradas | la mitad, de 25 a 38 µs; de 8 a 12 µs | 7,95 ps, 33,3 µs; 12,0 µs |
| Tras 2 s de reposo, corridas de hasta 8 ms | de 5 a 9,5 veces más lento | de 4,9 a 9,5 |
| Tras 2 s de reposo, corridas de 32 y de 128 ms | una mezcla; 141 y 950 µs | 1,18 a 1,19 veces de mediana, con corridas a más de 6; 140,7 y 944 µs |

- **La primera versión de GPU empata con los 8 hilos de la CPU en lo que más pesa.** Las
  capas lineales son más del 90 % del tiempo del modelo. Con 256 filas la GPU da de 135 a
  141 GFLOP/s y la CPU con 8 hilos de 141 a 149: menos del 1 % de lo nominal de la tarjeta.
- **La GPU gana en el medio.** Con una fila pierde contra un hilo de CPU, porque cada hilo de
  GPU hace sus 256 productos uno tras otro y tarda 37 µs. Con 16 y con 64 filas gana en las
  cinco capas, de 1,3 a 3 veces, y con 4 filas en tres de ellas. Con 256 la CPU la alcanza: a
  la CPU cada fila más le sigue rindiendo, y la GPU está saturada desde 64.
- **Solo dos operaciones ganan con claridad:** la GELU, 65 veces con 256 filas, y la
  convolución, 8,9. Son las que hacen poco por salida y no leen nada desordenado. Pesan poco
  en el modelo.
- **El LayerNorm no gana nunca.** Un hilo por fila pone todas las filas en un solo
  multiprocesador, y ese hilo recorre su fila tan en serie como la CPU, pero más despacio.
- **Con las copias casi nada gana.** Cada copia cuesta unos 32 µs aunque lleve una fila. Solo
  la GELU y las capas lineales de 16 y 64 filas quedan por encima de la CPU, y por poco.
- **Las operaciones de un elemento por hilo tardan lo que cuesta lanzarlas.** Embeddings,
  suma, convolución y GELU: entre 7,2 y 7,4 µs con cualquier cantidad de filas.
- **Qué frena a la capa lineal.** Es interpretación mía, a partir de los dos barridos: cada
  hilo que lee por su cuenta un lugar de la memoria le cuesta a su multiprocesador cerca de
  medio nanosegundo, y cuando los 32 hilos de un warp leen de menos líneas de 128 bytes el
  producto cuesta en proporción menos. En esta versión cada hilo lee su propia fila de la
  matriz, a 1 024 bytes de la de su vecino. No lo comprobé con contadores.
- **El reloj de la tarjeta cambia lo que se mide.** En reposo baja a 210 MHz y tras 2 s el
  mismo kernel tarda hasta 9,5 veces más, durante las primeras décimas de segundo.

En qué me equivoqué:

- **Creí que los hilos de una misma operación no se estorbaban.** Acerté lo que tarda un hilo
  solo, 22 ns por paso, y supuse que con 256 hilos cada uno iría igual. Van unas 6 veces más
  despacio. De ahí salen los 37 µs en lugar de 11 a 17, y los 141 de `fc2`.
- **Creí que las 256 filas del LayerNorm corrían en toda la tarjeta.** Corren en un
  multiprocesador de 38.
- **Busqué un cruce y hay dos.** No preví que la CPU con 8 hilos alcanzara a la GPU con 256
  filas.
- **Sobrestimé esta versión con 256 filas.** Esperaba de 150 a 500 GFLOP/s y quedó debajo del
  mínimo.
- **Subestimé la GELU.** Con 262 144 valores tarda lo mismo que un kernel vacío.
- **No sabía que el reloj de la tarjeta cambiaba,** ni que tardaba tanto en volver.

Qué significa para el proyecto:

- **`GPU-naive` queda definida y medida.** Contra estos números se mide cada optimización.
- **Los datos dicen por dónde empezar a optimizar.** Primero, que los hilos de un warp lean
  juntos: la matriz traspuesta, como la que ya usa `cpu_opt`. Segundo, un LayerNorm que
  reparta la fila entre los hilos de un bloque. Tercero, lanzar menos kernels por paso: solo
  lanzar los 75 son 0,53 ms, lo mismo que tarda la CPU en hacer todas esas operaciones.
- **Armado con estos kernels, un paso de decode de una secuencia perdería contra un hilo de
  CPU,** por unas 4 veces. Es una previsión: se mide con el motor.
- **Los datos tienen que quedarse en la GPU,** como ya decía la entrada 1.
- **El arnés mide la GPU de otra manera desde ahora:** 500 ms de trabajo previo y corridas de
  20 ms. De la entrada 1 cambia el costo de lanzar un kernel, 7,1 µs y no 8,5; sus tiempos de
  kernels grandes se sostienen.
- **Un servidor que estuvo 2 s sin peticiones atiende la siguiente con la tarjeta a 210 MHz.**
  Hasta 9,5 veces más lenta durante las primeras décimas de segundo. Habrá que medirlo con el
  servidor.

Límites:

- Una sola tarjeta, bajo WSL 2 y con el controlador de Windows, que es quien decide el reloj.
  En la T4 de Colab puede ser distinto.
- La explicación de las lecturas separadas sale de dos barridos y no de contadores: `ncu` no
  funciona bajo WSL.
- Solo los tamaños del modelo entrenado: hasta 256 filas y matrices de hasta 1 MB.
- El tiempo de un kernel es el de muchos lanzamientos iguales seguidos. En el motor los
  kernels se alternan.
- Las copias son síncronas y desde memoria paginable.
- `cpu_mt` se midió con 8 hilos y repartiendo siempre; «la mejor CPU» es el mínimo de las
  formas medidas, no una medición del motor.
- Lo que sumarían las operaciones en el modelo es una cuenta, y no incluye la atención.
- Los bloques son de 256 hilos; no probé otros tamaños.
- La cota de `erff` que usa la prueba es la que documenta CUDA, que sale de pruebas y no está
  garantizada; por eso la tolerancia de la GELU deja margen.
- No sé por qué cambió `cpu_seq` en `launch_overhead_bench`. Ese lazo está en un archivo
  `.cu`, que `nvcc` compila sin `-falign-loops=64`; mi sospecha, sin comprobar, es la del lazo
  de la entrada 9: dónde quedó en el ejecutable.

### Siguiente

- La atención en la GPU y el prefill completo, comparado con PyTorch.
- El KV cache y el paso de decode en la GPU: ahí se mide lo que aquí es una cuenta.
- La capa lineal optimizada, un paso por vez. El primero es la matriz traspuesta: si lo que
  se paga son las líneas de memoria, con los 32 hilos de un warp leyendo 32 valores seguidos
  el producto tiene que costar varias veces menos.
- Un LayerNorm con un bloque por fila.
- Repetir todo en la T4 de Colab, y mirar ahí el reloj.
- Pasar el lazo de CPU de `launch_overhead_bench` a un archivo `.cpp`.
- Medir en el servidor la primera petición tras un reposo.

## 12. La atención en la GPU y el prefill completo

- **Fecha:** 2026-12-15
- **Benchmarks:** `gpu_attention_bench` y `gpu_prefill_bench`
- **Máquina:** `rtx3060ti`
- **Datos:** [`gpu_attention.csv`](../results/rtx3060ti/gpu_attention.csv) y
  [`gpu_prefill.csv`](../results/rtx3060ti/gpu_prefill.csv), en `results/rtx3060ti/`, y el de
  control en [`gpu_prefill_control/`](../results/rtx3060ti/gpu_prefill_control)
- **Figuras:** [`gpu_attention.png`](../results/rtx3060ti/gpu_attention.png),
  [`gpu_attention_parts.png`](../results/rtx3060ti/gpu_attention_parts.png),
  [`gpu_attention_window.png`](../results/rtx3060ti/gpu_attention_window.png),
  [`gpu_prefill.png`](../results/rtx3060ti/gpu_prefill.png) y
  [`gpu_prefill_ops.png`](../results/rtx3060ti/gpu_prefill_ops.png)

### Pregunta

Con la atención ya están en la GPU todas las operaciones del modelo, y el motor puede procesar
un prompt entero ahí. ¿Da los mismos logits que PyTorch? ¿Cuánto tarda hasta el primer token
frente a la CPU, y desde qué largo de prompt gana? ¿En qué se va ese tiempo? ¿Y cómo crece el
costo de la atención con el largo de la secuencia, completa y con una ventana de 128?

Es la versión `GPU-naive` de la atención y del prefill. Los pesos quedan en la GPU; por prompt
suben los tokens y bajan los logits de la última posición. El paso de decode queda para el PR
siguiente.

### Qué esperaba

Escrito antes de programar los kernels. La atención va en su forma más directa, en tres
kernels que se pasan por la memoria global la matriz entera de puntajes, una fila por consulta
y cabeza y una columna por clave:

1. los puntajes, con un hilo por consulta, cabeza y clave, que hace los 64 productos;
2. el softmax, con un hilo por consulta y cabeza, que recorre su fila tres veces;
3. la mezcla, con un hilo por salida, que suma los valores por su parte.

Los hilos de las claves que la consulta no atiende se lanzan igual y no hacen nada. Uso lo
medido en la entrada 11: 7,2 µs por lanzamiento, 14,3 ps por producto cuando cada hilo lee su
propia línea de memoria, y unos 0,8 ns por paso y por multiprocesador en un kernel de un hilo
por fila. Los tiempos de CPU son los de las entradas 7, 9 y 10.

- **Atención del modelo entrenado, 256 posiciones** (4 cabezas, 8,4 millones de productos sin
  contar los enmascarados). Puntajes: entre 100 y 200 µs, porque dos claves vecinas están a
  256 bytes. Softmax: entre 100 y 250 µs; son 1 024 hilos, 4 bloques, y a uno le tocan las 64
  filas más largas. Mezcla: entre 10 y 30 µs, porque ahí los 32 hilos de un warp leen valores
  seguidos. En total entre 220 y 480 µs. La CPU tarda 5,14 ms en un hilo y 0,79 con 16: entre
  11 y 23 veces y entre 1,6 y 3,6.
- **Con pocas posiciones** manda lanzar tres kernels: entre 22 y 25 µs con una, contra los 0,3
  de la CPU. Con 16, cerca del empate (la CPU tarda 23 µs), y con 64 la GPU entre 3 y 6 veces
  más rápida: el cruce, entre 16 y 64 posiciones.
- **La forma de los modelos grandes del enunciado** (S4: `d_model` 1 024, 16 cabezas), con 2 048
  posiciones: 2 150 millones de productos. Puntajes entre 30 y 60 ms, softmax entre 3 y 15 y
  mezcla entre 3 y 15: de 36 a 90 ms. La CPU debería tardar 1,3 s en un hilo y unos 0,2 con 16:
  la GPU, entre 15 y 36 veces y entre 2 y 5,5. La matriz de puntajes ocupa 268 MB.
- **Con ventana de 128** y 2 048 posiciones hay 8 veces menos productos. En la CPU espero que
  tarde 8 veces menos. En la GPU menos que eso, entre 4 y 7 veces, porque se lanzan igual los
  67 millones de hilos de la matriz entera y 94 de cada 100 no hacen nada.
- **Cómo crece con N.** La atención completa, con el cuadrado: de 1 024 a 2 048 posiciones,
  entre 3,7 y 4,3 veces en las dos. Con ventana, en la CPU con N, 2 veces; en la GPU entre 2 y
  3, por los hilos que no hacen nada, que siguen creciendo con el cuadrado.
- **Prefill de 256 tokens.** La entrada 11 suma 20,9 ms sin la atención. Con ella, guardar
  claves y valores y las dos copias: entre 21,5 y 24,5 ms. Contra los 34,5 de la CPU con 16
  hilos, entre 1,4 y 1,6 veces; contra los 189 de `cpu_opt`, entre 7,7 y 8,8; contra los 887 de
  `cpu_seq`, entre 36 y 41.
- **Prompts más cortos,** contra la mejor CPU: con 128 tokens, 1,9 veces; con 64, 2,4; con 32,
  entre 2,7 y 3,2; con 8, entre 1,4 y 1,9. Con un token la GPU pierde: entre 1,9 y 2,3 ms
  contra 1,2. El cruce, entre 1 y 8 tokens.
- **La suma de los kernels medidos solos es pesimista.** Los que tardan 7,2 µs no tardan eso en
  la tarjeta: es lo que le cuesta al host lanzarlos. En el motor el host se adelanta mientras
  corre un kernel largo, y esos lanzamientos quedan ya encolados. Espero que el prefill de un
  token tarde entre 0 y 15 % menos que la suma, y el de 256 entre 0 y 2 %.
- **En qué se va el prefill de 256:** las capas lineales entre 77 y 81 %, el LayerNorm 13 o 14,
  la atención entre 6 y 12 y lo demás menos de 1.
- **Los resultados.** En la emulación, los mismos logits bit a bit que el motor de CPU en su
  forma directa. En la GPU, un error contra PyTorch de menos de 3 · 10⁻⁵ en los logits, 2 · 10⁻⁶
  relativo al mayor, y los mismos tokens: en cada posición de las 17 secuencias de referencia el
  más probable tiene que ser el que eligió PyTorch.

### Qué se compara

**La atención sola** (`gpu_attention_bench`), con las claves y los valores ya guardados. Dos
formas: la del modelo entrenado, con lo que sale de su primera capa, y la de los modelos
grandes del enunciado, con 16 cabezas, `d_model` 1 024 y valores al azar entre −1 y 1; esta
última, completa y con ventana de 128.

| Variante | Qué mide |
|---|---|
| `cpu_seq` | La atención en un hilo de CPU |
| `cpu_mt` | Repartida entre 16 hilos, siempre, como en la entrada 10 |
| `gpu_naive` | Los tres kernels, con los datos ya en la GPU |
| `gpu_naive_scores`, `_softmax`, `_mix` | Cada uno de los tres, medido solo |
| `gpu_naive_e2e` | Sube `qkv`, guarda claves y valores, corre la atención y baja la salida |

«La mejor CPU» es la más rápida de las dos primeras.

**El prefill entero** (`gpu_prefill_bench`), con el modelo entrenado y prompts de 1 a 256
tokens: `cpu_seq`; `cpu_opt`, con las capas lineales rápidas en un hilo; `cpu_mt`, el motor de
la entrada 10 con 2, 4, 8 y 16 hilos, que reparte cuando conviene; y `gpu_naive`. En la GPU
cuenta todo, desde que los tokens están en el host hasta que los logits vuelven.

`gpu_naive_op` es la misma pasada con un evento CUDA después de cada operación. Da cuánto tardó
cada una dentro del modelo, con su espera anterior incluida, y no medida sola.

Fijo en todo: lo mismo que en la entrada 11.

### Cómo se midió

Mediana de 20 corridas tras 3 de calentamiento. La GPU, con eventos CUDA, tras 500 ms de
trabajo previo y con corridas de al menos 20 ms, como desde la entrada 11. Las operaciones
dentro del prefill, con 20 pasadas marcadas. Dos corridas completas con la máquina en reposo; se
versiona la segunda. En la misma corrida se comprueba que la GPU da lo mismo que la CPU, con
10⁻⁵ de tolerancia relativa al mayor valor.

```
./build-cuda/gpu_attention_bench --csv results/rtx3060ti/gpu_attention.csv
./build-cuda/gpu_prefill_bench --csv results/rtx3060ti/gpu_prefill.csv
```

Como control se repitió `gpu_kernels_bench`, de la entrada 11, en la misma tanda: está en
`results/rtx3060ti/gpu_prefill_control/`. Antes hubo una tanda de exploración con 5 corridas,
que no se versiona. Antes de la tanda definitiva se comprobó dos veces que no hubiera ningún
juego abierto: CPU entre 1 y 2 % en promedio, con picos de 4 %, y la GPU en 0 %.

### Resultado

#### La GPU da lo mismo que PyTorch

`gpu_reference_test` corre los 17 prompts de referencia en la GPU:

| Modelo | Mayor error en los logits | Relativo al mayor logit | Tokens iguales |
|---|---:|---:|---|
| El entrenado, 5 prompts | 1,2 · 10⁻⁵ | 8,3 · 10⁻⁷ | 201 de 201 |
| Con ventana, 4 prompts | 6,0 · 10⁻⁸ | 2,4 · 10⁻⁷ | 58 de 58 |
| Angosto, 4 prompts | 4,5 · 10⁻⁸ | 2,0 · 10⁻⁷ | 40 de 40 |
| Con filtro de 6, 4 prompts | 3,0 · 10⁻⁸ | 2,0 · 10⁻⁷ | 52 de 52 |

El motor de CPU tenía 1,4 · 10⁻⁵ y 8,9 · 10⁻⁷ con el modelo entrenado: los dos se apartan de
PyTorch lo mismo. Los tokens se comprueban con un solo forward sobre el prompt seguido de lo que
generó PyTorch: en cada posición el más probable es el que eligió PyTorch.

En la emulación los logits son idénticos bit a bit a los del motor de CPU. La atención sola se
aparta de la CPU 1,8 · 10⁻⁷ como mucho, el 1,7 % de su tolerancia. `compute-sanitizer` no
encontró errores de memoria en las pruebas de los kernels, del motor ni contra PyTorch.

#### La atención sola

Con la forma del modelo entrenado, 4 cabezas. Las tres últimas columnas, cuántas veces más rápida
es la GPU; por debajo de 1 gana la CPU:

| Posiciones | CPU, un hilo | CPU, 16 hilos | GPU | Contra un hilo | Contra la mejor CPU | Con copias |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,294 µs | 86,8 µs | 22,2 µs | 0,01 | 0,01 | 0,00 |
| 4 | 2,08 µs | 265 µs | 22,5 µs | 0,09 | 0,09 | 0,02 |
| 16 | 23,6 µs | 269 µs | 26,7 µs | 0,88 | 0,88 | 0,25 |
| 64 | 335 µs | 307 µs | 48,3 µs | 6,95 | 6,36 | 1,88 |
| 256 | 5,22 ms | 812 µs | 305 µs | 17,12 | 2,66 | 1,59 |

Con la forma de los modelos grandes, 16 cabezas, completa:

| Posiciones | CPU, un hilo | CPU, 16 hilos | GPU | Contra un hilo | Contra la mejor CPU | Con copias |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 364 µs | 312 µs | 42,6 µs | 8,55 | 7,32 | 1,80 |
| 64 | 1,37 ms | 406 µs | 98,3 µs | 13,98 | 4,13 | 1,44 |
| 128 | 5,43 ms | 789 µs | 243 µs | 22,33 | 3,24 | 1,49 |
| 256 | 21,1 ms | 2,28 ms | 772 µs | 27,38 | 2,96 | 1,80 |
| 512 | 85,6 ms | 8,31 ms | 3,25 ms | 26,37 | 2,56 | 2,01 |
| 1 024 | 347 ms | 33,4 ms | 12,7 ms | 27,27 | 2,62 | 2,27 |
| 2 048 | 1,59 s | 138 ms | 54,4 ms | 29,20 | 2,53 | 2,35 |

![Tiempo de la atención completa con d_model 1024 y 16 cabezas, en CPU y en GPU](../results/rtx3060ti/gpu_attention.png)

Y con ventana de 128:

| Posiciones | CPU, un hilo | CPU, 16 hilos | GPU | Contra un hilo | Contra la mejor CPU | Con copias |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 15,8 ms | 1,76 ms | 527 µs | 29,96 | 3,33 | 1,76 |
| 512 | 36,8 ms | 3,73 ms | 1,32 ms | 27,93 | 2,84 | 1,73 |
| 1 024 | 79,1 ms | 7,83 ms | 2,92 ms | 27,08 | 2,68 | 1,63 |
| 2 048 | 163 ms | 15,9 ms | 6,59 ms | 24,78 | 2,42 | 1,50 |

#### En qué se va la atención

| `d_model` | Ventana | Posiciones | Puntajes | Softmax | Mezcla | Puntajes, por producto | Mezcla, por producto | Softmax, por clave |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | no | 256 | 126 µs | 156 µs | 24,0 µs | 15,0 ps | 2,9 ps | 1 184 ps |
| 1 024 | no | 256 | 489 µs | 191 µs | 102 µs | 14,5 ps | 3,0 ps | 364 ps |
| 1 024 | no | 512 | 1,92 ms | 967 µs | 421 µs | 14,3 ps | 3,1 ps | 460 ps |
| 1 024 | no | 1 024 | 7,54 ms | 3,70 ms | 1,73 ms | 14,0 ps | 3,2 ps | 441 ps |
| 1 024 | no | 2 048 | 31,6 ms | 16,7 ms | 7,15 ms | 14,7 ps | 3,3 ps | 498 ps |
| 1 024 | 128 | 2 048 | 3,77 ms | 2,22 ms | 689 µs | 14,5 ps | 2,7 ps | 546 ps |

![Tiempo de cada uno de los tres kernels de la atención en la GPU](../results/rtx3060ti/gpu_attention_parts.png)

Los puntajes y la mezcla hacen los mismos productos y leen las mismas cantidades de datos. La
diferencia es qué leen los 32 hilos de un warp en el mismo momento: en los puntajes, 32 claves
distintas, a 256 bytes una de otra; en la mezcla, 32 valores seguidos. El producto cuesta entre
14,0 y 15,0 ps en un caso y entre 2,7 y 3,3 en el otro: de 4,4 a 5,5 veces menos.

El softmax no hace productos y se lleva entre la cuarta parte y la mitad del tiempo. Los tres kernels medidos
por separado suman entre 0,99 y 1,04 veces lo que tardan juntos.

#### La ventana y el largo

Cuántas veces menos tarda con ventana de 128 que completa:

| Posiciones | Productos | CPU, un hilo | CPU, 16 hilos | GPU | Puntajes | Softmax | Mezcla |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 1,34 | 1,34 | 1,30 | 1,47 | 1,34 | 1,93 | 1,45 |
| 512 | 2,29 | 2,33 | 2,23 | 2,46 | 2,27 | 2,95 | 2,65 |
| 1 024 | 4,27 | 4,39 | 4,27 | 4,36 | 4,16 | 4,53 | 5,15 |
| 2 048 | 8,26 | 9,73 | 8,64 | 8,26 | 8,40 | 7,53 | 10,37 |

Cuántas veces más tarda al duplicar el largo, con `d_model` 1 024:

| | 128 a 256 | 256 a 512 | 512 a 1 024 | 1 024 a 2 048 |
|---|---:|---:|---:|---:|
| CPU, un hilo, completa | 3,89 | 4,05 | 4,06 | 4,57 |
| CPU, un hilo, ventana |  | 2,33 | 2,15 | 2,06 |
| CPU, 16 hilos, completa | 2,89 | 3,64 | 4,02 | 4,12 |
| CPU, 16 hilos, ventana |  | 2,13 | 2,10 | 2,04 |
| GPU, completa | 3,17 | 4,20 | 3,93 | 4,27 |
| GPU, ventana |  | 2,50 | 2,22 | 2,26 |
| GPU, puntajes, completa | 3,80 | 3,93 | 3,92 | 4,20 |
| GPU, puntajes, ventana |  | 2,33 | 2,14 | 2,08 |
| GPU, softmax, completa | 2,06 | 5,05 | 3,83 | 4,51 |
| GPU, softmax, ventana |  | 3,31 | 2,49 | 2,72 |
| GPU, mezcla, completa | 4,44 | 4,12 | 4,12 | 4,12 |
| GPU, mezcla, ventana |  | 2,26 | 2,12 | 2,05 |

![Tiempo de la atención completa y con ventana de 128, en CPU y en GPU](../results/rtx3060ti/gpu_attention_window.png)

Con los dos ejes logarítmicos la atención completa sube con pendiente 2 y la de ventana, desde
256 posiciones, con pendiente 1.

Con la ventana, 94 de cada 100 hilos de los puntajes no hacen nada, y no se nota: el producto
cuesta 14,5 ps con ventana y 14,7 sin ella.

#### El prefill entero

| Tokens | `cpu_seq` | `cpu_opt` | La mejor CPU | Hilos | GPU | Contra la mejor CPU | GPU, por token |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3,61 ms | 1,36 ms | 1,35 ms | 16 | 2,22 ms | 0,61 | 2,22 ms |
| 2 | 6,89 ms | 1,97 ms | 1,96 ms | 16 | 2,23 ms | 0,88 | 1,12 ms |
| 4 | 13,6 ms | 2,28 ms | 2,28 ms | 1 | 2,28 ms | 1,00 | 570 µs |
| 8 | 27,3 ms | 4,26 ms | 3,81 ms | 16 | 2,37 ms | 1,61 | 296 µs |
| 16 | 54,1 ms | 8,44 ms | 6,45 ms | 2 | 2,93 ms | 2,20 | 183 µs |
| 32 | 109 ms | 17,2 ms | 10,7 ms | 4 | 3,82 ms | 2,81 | 119 µs |
| 64 | 218 ms | 37,6 ms | 15,2 ms | 8 | 6,37 ms | 2,38 | 99,5 µs |
| 128 | 439 ms | 81,9 ms | 22,0 ms | 8 | 11,9 ms | 1,84 | 93,1 µs |
| 256 | 891 ms | 186 ms | 33,4 ms | 16 | 22,5 ms | 1,48 | 88,0 µs |

![Tiempo hasta el primer token según el largo del prompt, en CPU y en la primera versión de GPU](../results/rtx3060ti/gpu_prefill.png)

La GPU tarda casi lo mismo con 1 token que con 8: 2,22 y 2,37 ms. Empata con la CPU con 4 tokens
y le saca la mayor ventaja con 32, 2,81 veces. Con 256 tokens cada token cuesta 88 µs.

#### En qué se va el prefill

Microsegundos por operación, sumando las 6 capas:

| Operación | 1 token | 8 tokens | 32 tokens | 64 tokens | 128 tokens | 256 tokens | Parte con 256 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fc2` | 852 | 867 | 865 | 1 691 | 3 335 | 5 833 | 25,7 % |
| `fc1` | 239 | 238 | 864 | 1 488 | 2 934 | 5 646 | 24,9 % |
| `qkv` | 242 | 240 | 653 | 1 277 | 2 307 | 4 380 | 19,3 % |
| `proj` | 270 | 257 | 241 | 443 | 854 | 1 473 | 6,5 % |
| LayerNorm | 467 | 567 | 926 | 1 053 | 1 595 | 3 083 | 13,6 % |
| Atención: puntajes | 33 | 60 | 78 | 101 | 288 | 763 | 3,4 % |
| Atención: softmax | 27 | 33 | 80 | 173 | 411 | 939 | 4,1 % |
| Atención: mezcla | 37 | 28 | 40 | 45 | 67 | 151 | 0,7 % |
| Suma | 143 | 112 | 141 | 79 | 80 | 92 | 0,4 % |
| Embeddings, convolución, GELU y guardar claves y valores | 109 | 111 | 95 | 119 | 105 | 124 | 0,5 % |
| Logits | 39 | 39 | 39 | 39 | 39 | 39 | 0,2 % |
| Copias | 94 | 95 | 136 | 97 | 110 | 111 | 0,5 % |
| Todo, con marcas | 2 593 | 2 674 | 4 128 | 6 624 | 12 146 | 22 654 | 100 % |
| Todo, sin marcas | 2 217 | 2 367 | 3 821 | 6 368 | 11 923 | 22 528 | |

![En qué se va el prefill en la GPU, sumando las 6 capas](../results/rtx3060ti/gpu_prefill_ops.png)

Con 256 tokens las capas lineales, con los logits, son el 76,7 %; el LayerNorm, el 13,6; la
atención, el 8,2.

Las marcas cuestan: con un token la pasada marcada tarda 376 µs más, un 17 %, y con 256 tokens
126 µs, un 0,6 %.

#### La suma de los kernels medidos solos

| Filas | Operaciones de la entrada 11 | Atención | Guardar claves y valores | Suma | Prefill entero | Entero / suma |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2,09 ms | 0,13 ms | 0,04 ms | 2,26 ms | 2,22 ms | 0,979 |
| 4 | 2,15 ms | 0,14 ms | 0,04 ms | 2,33 ms | 2,28 ms | 0,978 |
| 16 | 2,75 ms | 0,16 ms | 0,04 ms | 2,95 ms | 2,93 ms | 0,992 |
| 64 | 6,03 ms | 0,29 ms | 0,04 ms | 6,37 ms | 6,37 ms | 1,000 |
| 256 | 20,80 ms | 1,83 ms | 0,04 ms | 22,68 ms | 22,53 ms | 0,993 |

#### Controles y dispersión

`gpu_kernels_bench` contra la entrada 11: los kernels de GPU cambiaron 0,23 % en la fila típica y
1,8 % en la peor. El motor de CPU contra las entradas 9 y 10: `cpu_seq` cambia entre 0,5 y 3,3 %
en el prefill; `cpu_opt`, entre −1,7 y +10 %, lo peor con un token; con 8 y 16 hilos, entre −3,2
y +9,6 %.

En los últimos 45 segundos de la tanda, cuando ya solo corría el control, otro programa empezó a
usar la GPU. La atención y el prefill habían terminado dos minutos y medio antes. Las filas del
control medidas en ese rato coinciden con las de la primera corrida: ninguna cambia más de 5,6 %.

| Variante | Rango entre cuartiles, típico | El peor | Entre corridas, típico | El peor |
|---|---:|---:|---:|---:|
| Atención, `gpu_naive` | 0,12 % | 2,1 % | 0,30 % | 8,9 % |
| Atención, `cpu_seq` | 0,73 % | 2,1 % | 0,30 % | 2,3 % |
| Atención, `cpu_mt` | 2,31 % | 14,5 % | 1,10 % | 3,3 % |
| Prefill, `gpu_naive` | 0,49 % | 1,0 % | 0,26 % | 0,7 % |
| Prefill, `cpu_opt` | 4,19 % | 6,6 % | 1,65 % | 5,5 % |
| Prefill, `cpu_mt` | 3,57 % | 13,9 % | 2,57 % | 18,8 % |
| Prefill, `gpu_naive_op` | 8,39 % | 517 % | 0,68 % | 153 % |

#### Lo que salió mal

- **Las operaciones cortas dentro del prefill no se pueden leer una por una.** Los embeddings,
  que son un solo kernel, dieron 12,8 µs con 32 tokens y 32 µs con 8 y con 64, con un rango entre
  cuartiles de cinco veces la mediana. El tiempo entre dos marcas seguidas cae en una operación o
  en la de al lado. Las que suman más de 200 µs sí repiten: entre una corrida completa y la otra
  cambian 0,4 % en el caso típico y 2,3 en el peor. Las de menos, hasta 2,5 veces.
- **La primera figura de la ventana no mostraba la pendiente.** Con largos de 128 a 2 048 la
  figura salía con el eje horizontal lineal. Agregué 32 y 64 posiciones antes de la tanda
  definitiva.
- **Las pruebas en emulación tardaban minutos en esta máquina.** La emulación usa un hilo de CPU
  por cada hilo del bloque. Con bloques de 256 la prueba del motor tardó 283 s; con bloques de
  32, 9. Ningún kernel depende de ese tamaño, así que la emulación usa 32. Con `nvcc` siguen
  siendo 256, que es lo que se midió.
- **En la emulación no entra la prueba completa.** Aun así, ahí se prueban secuencias de hasta 40
  tokens del modelo entrenado, y los dos prompts más largos solo con `nvcc`.

### Conclusión

| Qué | Esperaba | Medí |
|---|---|---|
| Atención, 256 posiciones | de 220 a 480 µs | 305 µs |
| Puntajes, softmax y mezcla | de 100 a 200, de 100 a 250 y de 10 a 30 µs | 126, 156 y 24 µs |
| Contra un hilo y contra 16 | de 11 a 23 y de 1,6 a 3,6 veces | 17,1 y 2,66 |
| Con una posición | de 22 a 25 µs | 22,2 µs |
| Cruce con la CPU | entre 16 y 64 posiciones; con 64, de 3 a 6 veces | 0,88 con 16 y 6,36 con 64 |
| `d_model` 1 024, 2 048 posiciones | de 36 a 90 ms | 54,4 ms |
| Puntajes, softmax y mezcla | de 30 a 60, de 3 a 15 y de 3 a 15 ms | 31,6, 16,7 y 7,15 ms |
| La CPU, en un hilo y con 16 | 1,3 s y unos 0,2 | 1,59 s y 0,138 |
| Contra un hilo y contra 16 | de 15 a 36 y de 2 a 5,5 veces | 29,2 y 2,53 |
| Con ventana, en la CPU | 8 veces menos | 9,7 en un hilo y 8,6 con 16 |
| Con ventana, en la GPU | de 4 a 7 veces menos | 8,3 |
| De 1 024 a 2 048, completa | de 3,7 a 4,3 veces | 4,27 en la GPU y 4,57 en un hilo de CPU |
| De 1 024 a 2 048, con ventana | 2 en la CPU y de 2 a 3 en la GPU | 2,06 y 2,26 |
| Prefill de 256 tokens | de 21,5 a 24,5 ms | 22,5 ms |
| Contra la mejor CPU, `cpu_opt` y `cpu_seq` | de 1,4 a 1,6, de 7,7 a 8,8 y de 36 a 41 veces | 1,48, 8,27 y 39,6 |
| Prefill de 128, 64, 32 y 8 tokens | 1,9, 2,4, de 2,7 a 3,2 y de 1,4 a 1,9 veces | 1,84, 2,38, 2,81 y 1,61 |
| Prefill de un token | de 1,9 a 2,3 ms; pierde contra 1,2 | 2,22 ms contra 1,35 |
| Cruce del prefill | entre 1 y 8 tokens | empate con 4 |
| El prefill frente a la suma de sus kernels | de 0 a 15 % menos con un token y de 0 a 2 con 256 | 2,1 y 0,7 % menos |
| Reparto: lineales, LayerNorm, atención y resto | de 77 a 81, 13 o 14, de 6 a 12 y menos de 1 % | 76,7, 13,6, 8,2 y 1,4 % |
| Error contra PyTorch | menos de 3 · 10⁻⁵ y 2 · 10⁻⁶; los mismos tokens | 1,2 · 10⁻⁵ y 8,3 · 10⁻⁷; todos iguales |

- **El motor de GPU funciona y da lo mismo que PyTorch:** 351 tokens de 351 en los cuatro
  modelos, con el mismo error que el motor de CPU.
- **Con esta primera versión la GPU ya gana en el prefill desde 8 tokens,** pero por poco: 1,48
  veces contra los 16 hilos de CPU con 256. Es 39,6 veces más rápida que la CPU en su forma
  directa.
- **Que los hilos de un warp lean juntos vale unas 5 veces.** En la entrada 11 dije que eso era
  lo que frenaba a la capa lineal, sin comprobarlo. La atención lo muestra: dos kernels con los
  mismos productos, uno con lecturas separadas y otro con lecturas seguidas, a 14,7 y 3,3 ps. La
  capa lineal está en 14,3, del lado malo, y se lleva el 77 % del prefill.
- **Lo medido se pudo prever.** El costo por producto de la entrada 11 predijo el de los
  puntajes, y la suma de los kernels medidos solos predice el prefill entero con 2 % de error o
  menos. Sirve para estimar cada optimización antes de hacerla.
- **El softmax es lo peor aprovechado de la atención.** Con `d_model` 1 024 y 2 048 posiciones
  cuesta 498 ps por clave, lo mismo que 34 productos de los puntajes, y no hace más que
  recorrerla tres veces.
- **La ventana rinde lo que promete.** 8,3 veces menos tiempo con 2 048 posiciones, los mismos
  8,3 que hay de menos en productos.

En qué me equivoqué:

- **Los hilos que no hacen nada son casi gratis.** Esperaba que lanzar los 67 millones de la
  matriz entera se comiera parte de lo que ahorra la ventana.
- **El softmax grande tardó más de lo previsto,** 16,7 ms contra 15 como mucho. Si el costo de un
  hilo por fila del LayerNorm se repartiera entre los 38 multiprocesadores serían 68 ps por
  valor, y son 498. No sé por qué. Mi sospecha, sin comprobar, es la caché: cada hilo recorre tres
  veces su fila, a 8 KB de la de su vecino, y entre una vuelta y la otra los demás hilos pueden
  haber desalojado lo que leyó.
- **Las lineales quedaron apenas debajo de lo que dije,** 76,7 %, y el resto apenas arriba.

Qué significa para el proyecto:

- **El orden de las optimizaciones queda confirmado.** Primero la capa lineal con lecturas
  seguidas: si su producto bajara de 14,3 a 3,3 ps, el prefill de 256 tokens pasaría de 22,5 a
  unos 9 ms. Después el LayerNorm. La atención, con 8 %, viene más tarde en este modelo.
- **También en los modelos grandes.** Con `d_model` 1 024 y 2 048 posiciones, las cuatro matrices
  de una capa son 25 800 millones de productos: a 14,3 ps, unos 370 ms por capa, contra 54 de la
  atención. Es una cuenta, no una medición.
- **La matriz de puntajes en memoria ya pesa:** 268 MB para 2 048 posiciones y 16 cabezas, por
  una sola secuencia. Para 16 a la vez serían 4,3 GB, más de la mitad de la tarjeta, antes de
  contar los pesos y el KV cache. La atención fusionada, que no la guarda, va a hacer falta por
  memoria además de por tiempo.
- **El servidor puede hacer el prefill en la GPU** salvo para prompts de menos de 4 tokens.

Límites:

- Una sola tarjeta, bajo WSL 2. Falta la T4.
- El prefill, solo con el modelo entrenado, hasta 256 tokens. Los modelos grandes están medidos
  solo en la atención, con valores al azar.
- Las lecturas seguidas o separadas son la diferencia principal entre los dos kernels, pero no la
  única: en la mezcla hay menos hilos y cada uno hace más pasos.
- El softmax medido solo se aplica una y otra vez sobre su resultado.
- Una petición por vez. La comparación con PyTorch es de resultados; la de tiempos viene después.

### Siguiente

- El KV cache y el paso de decode en la GPU, y con ellos la generación completa.
- La capa lineal con la matriz traspuesta, para que cada warp lea valores seguidos.
- El LayerNorm con un bloque por fila.
- La atención fusionada en un kernel, sin la matriz de puntajes en memoria.
- Mirar el softmax con contadores, en la T4 de Colab.

## 13. El paso de decode en la GPU

- **Fecha:** 2026-12-16
- **Benchmark:** `gpu_decode_bench`
- **Máquina:** `rtx3060ti`
- **Datos:** [`gpu_decode.csv`](../results/rtx3060ti/gpu_decode.csv) y el control en
  [`gpu_decode_control/`](../results/rtx3060ti/gpu_decode_control)
- **Figura:** [`gpu_decode.png`](../results/rtx3060ti/gpu_decode.png)

### Pregunta

¿Cuánto tarda la GPU en generar un token con el KV cache, según el contexto, y cuánto tardaría
sin él? ¿Le gana a la CPU? ¿En qué se va el paso?

### Qué esperaba

Escrito antes de programar. Un paso de decode son las mismas operaciones del prefill con una
fila, más correr el historial de la convolución. Son 105 kernels.

- **Con un token de contexto,** la suma de los kernels medidos solos: 2,09 ms de la entrada 11,
  0,13 de la atención, 0,09 de guardar claves, valores e historial y 0,06 de las copias: entre
  2,2 y 2,4 ms.
- **Con 255,** la atención crece poco: los puntajes a unos 15 µs por capa, el softmax a unos 20,
  porque sus 4 hilos recorren 256 claves tres veces, y la mezcla a 10. Entre 2,3 y 2,6 ms.
- **Contra la CPU en un hilo,** que tarda de 1,30 a 1,69 ms, la GPU pierde en todos los
  contextos: entre 0,5 y 0,75 veces.
- **Sin KV cache,** recalculando la secuencia, la GPU tarda lo que el prefill: 22,5 ms con 256.
  El cache lo haría entre 8,5 y 10 veces más rápido con 255 tokens, mucho menos que las 228 de
  la CPU en la entrada 6, y casi nada con menos de 8.
- **La ventana de 64** casi no se nota: menos de 5 % con 255 tokens.
- **En qué se va:** `fc2` cerca de 37 %, las otras lineales 34, el LayerNorm 20 y la atención
  entre 5 y 12. Es decir, en esperar a hilos que hacen sus productos uno tras otro, no en
  trabajo.
- **Los tokens generados,** uno por uno con el KV cache, iguales a los de PyTorch.

### Cómo se midió

`cpu_opt` es el motor en un hilo, que es como mejor hace un paso de una sola secuencia (entrada
10). `gpu_naive` es el paso con el KV cache, con los kernels de las entradas 11 y 12, desde que el
token está en el host hasta que vuelven sus logits; sin cache, el prefill de la secuencia entera.
Mediana de 20 corridas tras 3 de calentamiento, con el trabajo previo y las corridas largas de la
entrada 11. Dos corridas completas; se versiona la segunda. Como control se repitió
`gpu_prefill_bench`.

```
./build-cuda/gpu_decode_bench --csv results/rtx3060ti/gpu_decode.csv
```

### Resultado

Los 351 tokens de los 17 prompts de referencia, generados ahora de a uno con el KV cache, son los de
PyTorch. `compute-sanitizer`, sin errores.

| Contexto | CPU, un hilo | GPU | CPU / GPU | GPU sin cache | Sin / con | GPU, ventana de 64 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,26 ms | 2,20 ms | 0,57 | 2,22 ms | 1,01 | 2,21 ms |
| 8 | 1,35 ms | 2,22 ms | 0,61 | 2,36 ms | 1,07 | 2,22 ms |
| 32 | 1,29 ms | 2,26 ms | 0,57 | 3,68 ms | 1,63 | 2,27 ms |
| 64 | 1,37 ms | 2,32 ms | 0,59 | 6,32 ms | 2,73 | 2,31 ms |
| 128 | 1,47 ms | 2,37 ms | 0,62 | 11,9 ms | 5,02 | 2,29 ms |
| 255 | 1,64 ms | 2,47 ms | 0,67 | 22,6 ms | 9,17 | 2,29 ms |

![Tiempo de generar un token según el contexto, en un hilo de CPU y en la GPU, con y sin KV cache](../results/rtx3060ti/gpu_decode.png)

En qué se va el paso, sumando las 6 capas:

| Operación, en µs | Contexto 1 | Contexto 64 | Contexto 255 | Parte con 1 |
|---|---:|---:|---:|---:|
| `fc2` | 841 | 844 | 847 | 31,2 % |
| `fc1`, `qkv` y `proj` | 736 | 708 | 711 | 27,3 % |
| LayerNorm | 559 | 526 | 521 | 20,7 % |
| Atención | 104 | 191 | 355 | 3,9 % |
| Suma, convolución, historial, GELU, embeddings y guardar claves y valores | 265 | 223 | 203 | 9,8 % |
| Logits | 39 | 39 | 39 | 1,4 % |
| Copias | 116 | 119 | 112 | 4,3 % |
| Todo, con marcas | 2 698 | 2 660 | 2 817 | 100 % |

Los tiempos de `gpu_naive` cambian 0,3 % de una corrida a la otra en la fila típica y 1,0 % en la
peor. El prefill del control repite el de la entrada 12.

**Lo que salió mal.** La primera tanda no sirvió: a mitad de la segunda corrida otro programa empezó
a usar la tarjeta y el paso de decode midió 1,6 veces más, con un rango entre cuartiles normal. Solo
se notó porque las dos corridas no coincidían. Desde ahora el script de medición mira la memoria
ocupada de la tarjeta antes y después de cada benchmark, y repite el que coincidió con otro.

### Conclusión

| Qué | Esperaba | Medí |
|---|---|---|
| Con un token de contexto | de 2,2 a 2,4 ms | 2,20 ms |
| Con 255 | de 2,3 a 2,6 ms | 2,47 ms |
| Contra un hilo de CPU | de 0,5 a 0,75 veces | de 0,57 a 0,67 |
| El KV cache, con 255 tokens | de 8,5 a 10 veces más rápido | 9,2 |
| La ventana de 64, con 255 tokens | menos de 5 % | 7 % menos |
| `fc2`, otras lineales, LayerNorm y atención, con un token | 37, 34, 20 y de 5 a 12 % | 31, 27, 21 y 4 % |
| Los tokens | los de PyTorch | los de PyTorch |

- **En la GPU un paso de una secuencia es más lento que en un hilo de CPU,** en todos los contextos.
  No es por la cantidad de cuentas: son 5 millones de productos, y a su velocidad nominal la tarjeta
  los haría en menos de una milésima de ese tiempo. Es que cada hilo hace sus 256 o 1 024 productos
  en serie.
- **El KV cache vale mucho menos que en la CPU:** 9 veces con 255 tokens contra 228. La GPU recalcula
  256 posiciones en lo que tarda en hacer 9 pasos, porque con una fila casi toda la tarjeta espera.
  Por eso mismo el servidor tiene que hacer varios pasos a la vez.
- **Generar ya funciona de punta a punta en la GPU:** `generate --gpu`.

### Siguiente

- La capa lineal optimizada, que también tiene que servir con una sola fila.
- Varias secuencias en un mismo paso.

## 14. La capa lineal en la GPU, un paso de optimización por vez

- **Fecha:** 2026-12-16
- **Benchmarks:** `gpu_linear_bench`, `gpu_prefill_bench` y `gpu_decode_bench`
- **Máquina:** `rtx3060ti`
- **Datos:** [`gpu_linear.csv`](../results/rtx3060ti/gpu_linear.csv),
  [`gpu_prefill_linear.csv`](../results/rtx3060ti/gpu_prefill_linear.csv) y
  [`gpu_decode_linear.csv`](../results/rtx3060ti/gpu_decode_linear.csv), en `results/rtx3060ti/`
- **Figuras:** [`gpu_linear_fc1.png`](../results/rtx3060ti/gpu_linear_fc1.png),
  [`gpu_linear_big.png`](../results/rtx3060ti/gpu_linear_big.png) y
  [`gpu_prefill_linear.png`](../results/rtx3060ti/gpu_prefill_linear.png)

### Pregunta

La capa lineal es el 77 % del prefill y el 70 % del paso de decode, y rinde menos del 1 % de lo
nominal de la tarjeta. ¿Cuánto aporta cada paso al optimizarla? ¿Conviene el mismo kernel con
una fila y con 256? ¿Cuánto gana el motor entero?

### Qué esperaba

Escrito antes de ejecutar los kernels nuevos en la GPU. Los pasos:

1. **`warp`:** un warp por salida. Los 32 hilos leen 32 pesos seguidos y al final juntan sus
   sumas. Ataca dos cosas: las lecturas separadas y los productos en serie.
2. **`tiled`:** un bloque por cuadrado de 16 filas por 16 salidas, con sus tramos de entrada y de
   pesos en la memoria compartida. Cada valor leído de la global se usa 16 veces.
3. **`registers`:** lo mismo con 4 × 4 salidas por hilo, en registros. El bloque cubre 64 × 64,
   cada lectura global se usa 64 veces y cada lectura de la compartida, 4.

Lo que espero, con 14,3 ps por producto en la primera versión:

- **Con una fila,** `warp` deja a `fc1` y `proj` en lo que cuesta lanzar, entre 8 y 11 µs contra
  37, y a `fc2` entre 8 y 12 contra 141. `tiled` y `registers`, entre 15 y 50: sus hilos siguen
  haciendo los productos en serie.
- **Con 256 filas,** `warp` entre 2 y 5 ps por producto, como la mezcla de la atención: de 3 a 7
  veces más rápido. `tiled`, entre 1 y 3. `registers`, entre 0,3 y 1: de 2 a 6,7 TFLOP/s, entre
  el 12 y el 40 % de lo nominal. `fc1` pasaría de 957 a entre 25 y 70 µs.
- **El cruce** entre `warp` y `registers`, entre 4 y 32 filas.
- **En la capa de 1 024 a 4 096,** cuyos pesos son 16 MB y no entran en la caché de la tarjeta,
  la primera versión empeora y `registers` no, porque lee 64 veces menos.
- **Prefill de 256 tokens:** las lineales pasan de 17,4 ms a entre 0,5 y 1,5, y el total de 22,5 a
  entre 5,5 y 7. Pasarían a mandar el LayerNorm, 3,1 ms, y la atención, 1,9.
- **Paso de decode:** las lineales pasan de 1,64 ms a unos 0,25, y el total de 2,2 a 2,5 ms a
  entre 0,85 y 1,2: le ganaría por primera vez a la CPU, que tarda de 1,3 a 1,8.
- **Los resultados:** los mismos tokens que PyTorch. El error no tiene por qué crecer; sumar en
  32 partes suele redondear mejor que en fila.

### Cómo se midió

`gpu_linear_bench` mide cada kernel solo, con las capas del modelo entrenado y con la más grande de
los modelos del enunciado, de 1 024 a 4 096, con pesos al azar. El motor entero, con la capa lineal en
su primera versión (`gpu_naive`) y optimizada (`gpu_opt`), en la misma corrida; lo demás no cambia.
Mediana de 20 corridas, dos corridas completas, se versiona la segunda. Las salidas se comparan con
las de la CPU en la misma corrida.

Entre medir los kernels y medir el motor cambié una cosa: con qué criterio elige el motor entre
`warp` y `registers`. Está en «Lo que salió mal».

### Resultado

| Capa | Filas | Primera versión | `warp` | `tiled` | `registers` | Veces | GFLOP/s de la mejor |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 a 1 024 | 1 | 37,0 µs | 7,51 µs | 24,5 µs | 46,2 µs | 4,9 | 70 |
| 256 a 1 024 | 16 | 72,2 µs | 16,2 µs | 25,8 µs | 47,8 µs | 4,5 | 519 |
| 256 a 1 024 | 64 | 248 µs | 56,4 µs | 71,5 µs | 49,9 µs | 5,0 | 673 |
| 256 a 1 024 | 256 | 958 µs | 222 µs | 263 µs | 86,5 µs | 11,1 | 1 552 |
| 1 024 a 256 | 1 | 143 µs | 7,55 µs | 58,4 µs | 179 µs | 18,9 | 69 |
| 1 024 a 256 | 64 | 282 µs | 56,6 µs | 89,1 µs | 188 µs | 5,0 | 593 |
| 1 024 a 256 | 256 | 989 µs | 220 µs | 278 µs | 190 µs | 5,2 | 707 |
| 256 a 256 | 1 | 37,4 µs | 7,53 µs | 16,9 µs | 46,9 µs | 5,0 | 17 |
| 256 a 256 | 64 | 72,5 µs | 15,6 µs | 25,6 µs | 49,8 µs | 4,7 | 538 |
| 256 a 256 | 256 | 247 µs | 53,8 µs | 72,5 µs | 50,2 µs | 4,9 | 668 |
| 1 024 a 4 096 | 1 | 143 µs | 42,9 µs | 283 µs | 327 µs | 3,3 | 196 |
| 1 024 a 4 096 | 64 | 8,29 ms | 2,53 ms | 1,09 ms | 344 µs | 24,1 | 1 561 |
| 1 024 a 4 096 | 2 048 | 399 ms | 80,9 ms | 37,8 ms | 9,84 ms | 40,5 | 1 746 |

![Tiempo en la GPU de la capa lineal de 256 a 1024, con cada paso de optimización](../results/rtx3060ti/gpu_linear_fc1.png)

![Tiempo en la GPU de la capa lineal de 1024 a 4096, con cada paso de optimización](../results/rtx3060ti/gpu_linear_big.png)

El prefill del motor entero:

| Tokens | Mejor CPU | Primera versión | Lineal optimizada | Veces | Contra la CPU |
|---:|---:|---:|---:|---:|---:|
| 1 | 1,25 ms | 2,22 ms | 1,06 ms | 2,09 | 1,18 |
| 8 | 3,56 ms | 2,38 ms | 1,13 ms | 2,10 | 3,14 |
| 32 | 10,7 ms | 3,84 ms | 1,75 ms | 2,19 | 6,13 |
| 64 | 14,8 ms | 6,42 ms | 2,47 ms | 2,59 | 5,98 |
| 128 | 21,9 ms | 11,9 ms | 3,95 ms | 3,02 | 5,54 |
| 256 | 33,5 ms | 22,4 ms | 7,62 ms | 2,95 | 4,40 |

![Tiempo hasta el primer token con la capa lineal de GPU en su primera versión y optimizada](../results/rtx3060ti/gpu_prefill_linear.png)

Y el paso de decode:

| Contexto | CPU, un hilo | Primera versión | Lineal optimizada | Contra la CPU |
|---:|---:|---:|---:|---:|
| 1 | 1,45 ms | 2,24 ms | 1,15 ms | 1,26 |
| 64 | 1,55 ms | 2,34 ms | 1,15 ms | 1,35 |
| 255 | 1,92 ms | 2,48 ms | 1,21 ms | 1,58 |

El motor sigue dando los 351 tokens de PyTorch, con un error de 1,4 · 10⁻⁵ contra los logits de la CPU,
el mismo que antes. `compute-sanitizer`, sin errores.

**Lo que salió mal.**

- **La emulación aceptó código que `nvcc` no compila.** `warpSize` es una constante en la emulación y
  una variable en CUDA 12.1. Ahora los kernels usan una constante propia.
- **Elegir el kernel por la cantidad de filas era un error.** Puse el límite en 16 filas y con 16
  tokens el prefill salió más lento que la primera versión, 3,04 ms contra 2,95. Lo que decide es
  cuántas salidas hay en total: `registers` necesita muchos cuadrados de 64 × 64 para ocupar la
  tarjeta. Con el límite en 55 000 salidas el mismo prefill tarda 1,28 ms, y en los 32 casos medidos
  la regla elige la más rápida salvo en uno, donde pierde 14 %.

### Conclusión

| Qué | Esperaba | Medí |
|---|---|---|
| `warp` con una fila | de 8 a 12 µs | 7,5 µs en las tres capas del modelo: lo que cuesta lanzarlo |
| `tiled` y `registers` con una fila | de 15 a 50 µs | de 17 a 58 y de 46 a 179 |
| 256 filas, por producto | `warp` de 2 a 5 ps, `tiled` de 1 a 3, `registers` de 0,3 a 1 | 3,3, 3,9 y 1,3 en `fc1` |
| `fc1` con 256 filas | de 957 a entre 25 y 70 µs | 86,5 µs, 11 veces |
| Cruce entre `warp` y `registers` | entre 4 y 32 filas | depende de las salidas: 64 filas en `fc1`, 256 en `proj` y 16 en la grande |
| La capa grande con 2 048 filas | la primera empeora y `registers` no | de 14 a 46 ps por producto; `registers`, 1,15: 40 veces |
| Prefill de 256 tokens | de 5,5 a 7 ms | 7,62 ms, 2,95 veces |
| Paso de decode | de 0,85 a 1,2 ms | de 1,09 a 1,22 |

- **Con una fila alcanza con repartir la suma.** `fc2` pasa de 143 a 7,5 µs, 19 veces, sin memoria
  compartida. Con eso la GPU le gana por primera vez a la CPU en el decode, de 1,3 a 1,6 veces.
- **Con muchas filas lo que vale es volver a usar lo que se lee.** En la capa grande `registers` llega a
  1 750 GFLOP/s, 11 % de lo nominal, contra 43 de la primera versión.
- **`tiled` no gana en casi ningún caso.** Es un paso intermedio: trae los datos a la memoria compartida
  pero cada hilo los usa una sola vez, y sale más caro que leerlos bien de la global, que es `warp`.
- **`registers` no rinde en las capas del modelo entrenado.** `fc2` con 256 filas son 16 bloques para 38
  multiprocesadores, y cada bloque hace 32 tandas de traer y calcular, una tras otra: 190 µs aunque
  haya una fila o 256.
- **Ahora manda otra cosa.** En el prefill de 256 las lineales pasan de 17,4 a 2,6 ms y del 77 % al 33;
  el LayerNorm es el 39 % y la atención el 24. En el decode, el LayerNorm y lanzar kernels.

### Siguiente

- El LayerNorm con un warp por fila, la atención sin su matriz de puntajes y menos lanzamientos.
- Si la capa lineal vuelve a pesar: cuadrados más chicos para las capas de 256 salidas.

## 15. LayerNorm, atención y menos lanzamientos en la GPU

- **Fecha:** 2026-12-16
- **Benchmarks:** `gpu_attention_bench`, `gpu_prefill_bench` y `gpu_decode_bench`
- **Máquina:** `rtx3060ti`
- **Datos:** [`gpu_attention_opt.csv`](../results/rtx3060ti/gpu_attention_opt.csv),
  [`gpu_prefill_opt.csv`](../results/rtx3060ti/gpu_prefill_opt.csv) y
  [`gpu_decode_opt.csv`](../results/rtx3060ti/gpu_decode_opt.csv), en `results/rtx3060ti/`
- **Figuras:** [`gpu_attention_opt.png`](../results/rtx3060ti/gpu_attention_opt.png),
  [`gpu_prefill_opt.png`](../results/rtx3060ti/gpu_prefill_opt.png) y
  [`gpu_decode_opt.png`](../results/rtx3060ti/gpu_decode_opt.png)

### Pregunta

Con la capa lineal optimizada, lo que queda es el LayerNorm, la atención y el costo de lanzar
unos cien kernels por pasada. ¿Cuánto aporta optimizar cada cosa? ¿Hace falta la matriz de
puntajes en la memoria global?

### Qué esperaba

Escrito antes de ejecutar los kernels nuevos en la GPU. Los cambios, en el orden en que se
agregan:

1. **LayerNorm con un warp por fila.** Los 32 hilos se reparten la fila y juntan sus sumas con
   `shfl`. La fila se recorre en 8 pasos y no en 256, y las 256 filas ocupan 32 bloques y no uno.
2. **Atención en un solo kernel, sin la matriz de puntajes.** El softmax se hace sobre la marcha:
   se lleva el mayor puntaje visto, la suma y la salida, y si aparece uno mayor se reescala lo
   acumulado. En el prefill, un warp por consulta y cabeza (`fused`). En el decode, donde hay una
   sola consulta, 8 warps se reparten sus claves y al final juntan (`split`).
3. **Menos lanzamientos.** Las sumas residuales y la GELU las hace el kernel que calcula lo que
   se suma: de 105 kernels por pasada a 69.

Lo que espero:

- **LayerNorm:** de 169 µs con 256 filas a entre 7,5 y 10, casi lo que cuesta lanzarlo.
- **Atención, 256 posiciones y 4 cabezas:** de 305 µs a entre 40 y 100. Con 2 048 y 16 cabezas, de
  54 ms a entre 4 y 15; contra los 138 de la CPU, entre 9 y 35 veces.
- **`split` contra `fused`:** con una consulta sobre 256 claves gana `split`, entre 2 y 5 veces;
  con muchas consultas gana `fused`, porque sus warps leen a la par las mismas claves.
- **Prefill de 256 tokens:** entre 1,7 y 2,5 ms, entre 13 y 20 veces más rápido que los 16 hilos de
  la CPU.
- **Paso de decode:** entre 0,35 y 0,6 ms, entre 2,5 y 4,5 veces más rápido que la CPU. Casi todo
  va a ser lanzar kernels: lo que se calcula en cada uno dura uno o dos microsegundos.
- **Los resultados:** los mismos tokens que PyTorch y un error parecido.

### Cómo se midió

La atención sola, como en la entrada 12, con los mismos tres kernels y las dos versiones nuevas. El
motor entero, con cinco versiones en la misma corrida: la primera y cada optimización agregada a las
anteriores. Mediana de 20 corridas, dos corridas completas, se versiona la segunda.

### Resultado

| `d_model` | Ventana | Posiciones | La mejor CPU | Tres kernels | `fused` | `split` | Veces | Contra la CPU |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | no | 1 | 0,296 µs | 22,2 µs | 7,41 µs | 7,50 µs | 3,0 | 0,0 |
| 256 | no | 16 | 23,5 µs | 26,4 µs | 9,89 µs | 7,53 µs | 3,5 | 3,1 |
| 256 | no | 64 | 302 µs | 48,4 µs | 25,0 µs | 10,0 µs | 4,8 | 30,1 |
| 256 | no | 256 | 784 µs | 306 µs | 96,8 µs | 60,0 µs | 5,1 | 13,1 |
| 1 024 | no | 128 | 785 µs | 243 µs | 70,0 µs | 63,9 µs | 3,8 | 12,3 |
| 1 024 | no | 256 | 2,25 ms | 771 µs | 235 µs | 241 µs | 3,3 | 9,6 |
| 1 024 | no | 512 | 8,31 ms | 3,25 ms | 807 µs | 992 µs | 4,0 | 10,3 |
| 1 024 | no | 2 048 | 136 ms | 54,4 ms | 13,6 ms | 16,0 ms | 4,0 | 10,0 |
| 1 024 | 128 | 2 048 | 16,0 ms | 6,55 ms | 1,57 ms | 1,78 ms | 4,2 | 10,1 |

![Tiempo de la atención completa con d_model 1024, con la matriz de puntajes en memoria y sin ella](../results/rtx3060ti/gpu_attention_opt.png)

El prefill, agregando una optimización por vez:

| Tokens | Mejor CPU | Primera versión | + lineal | + LayerNorm | + atención | + menos lanzamientos | Veces | Contra la CPU |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,44 ms | 2,21 ms | 1,05 ms | 950 µs | 848 µs | 658 µs | 3,4 | 2,2 |
| 8 | 3,36 ms | 2,37 ms | 1,21 ms | 1,04 ms | 894 µs | 701 µs | 3,4 | 4,8 |
| 32 | 10,5 ms | 3,85 ms | 1,76 ms | 1,21 ms | 1,07 ms | 892 µs | 4,3 | 11,8 |
| 64 | 14,7 ms | 6,41 ms | 2,48 ms | 1,60 ms | 1,36 ms | 1,30 ms | 4,9 | 11,3 |
| 128 | 21,7 ms | 11,9 ms | 3,94 ms | 2,50 ms | 1,87 ms | 1,81 ms | 6,6 | 12,0 |
| 256 | 33,5 ms | 22,5 ms | 7,61 ms | 4,69 ms | 3,20 ms | 3,14 ms | 7,2 | 10,7 |

![Tiempo hasta el primer token en la GPU, agregando una optimización por vez](../results/rtx3060ti/gpu_prefill_opt.png)

Y el paso de decode:

| Contexto | CPU, un hilo | Primera versión | + lineal | + LayerNorm | + atención | + menos lanzamientos | Veces | Contra la CPU |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,45 ms | 2,21 ms | 1,07 ms | 960 µs | 860 µs | 672 µs | 3,3 | 2,2 |
| 64 | 1,58 ms | 2,33 ms | 1,09 ms | 997 µs | 902 µs | 667 µs | 3,5 | 2,4 |
| 255 | 1,92 ms | 2,50 ms | 1,39 ms | 1,12 ms | 853 µs | 726 µs | 3,4 | 2,6 |

![Tiempo de generar un token en la GPU, agregando una optimización por vez](../results/rtx3060ti/gpu_decode_opt.png)

Con todo optimizado, del prefill de 256 tokens las capas lineales son el 77 %, la atención el 10 y el
LayerNorm el 5. Los 351 tokens siguen siendo los de PyTorch, con un error de 1,9 · 10⁻⁵ contra los
logits de la CPU; `compute-sanitizer`, sin errores.

**Lo que salió mal.** Volví a elegir mal el límite entre dos kernels. Puse `split` hasta 32 consultas,
y la primera medición mostró que con 4 cabezas gana hasta 256, y con 16 hasta 128: lo que cuenta son
los pares de consulta y cabeza, unos 2 048. Con la regla corregida el prefill de 256 pasó de 3,38 a
3,14 ms.

### Conclusión

| Qué | Esperaba | Medí |
|---|---|---|
| LayerNorm, 256 filas | de 7,5 a 10 µs | 8,5 µs dentro del prefill |
| Atención, 256 posiciones y 4 cabezas | de 40 a 100 µs | 60 µs con `split` y 96 con `fused` |
| Atención, 2 048 posiciones y 16 cabezas | de 4 a 15 ms; de 9 a 35 veces contra la CPU | 13,6 ms; 10 veces |
| `split` o `fused` | `split` con una consulta, de 2 a 5 veces; `fused` con muchas | `split` hasta unos 2 048 pares, por 2,5 veces como mucho; no se midió con una sola consulta |
| Prefill de 256 tokens | de 1,7 a 2,5 ms; de 13 a 20 veces contra la CPU | 3,14 ms; 10,7 veces |
| Paso de decode | de 0,35 a 0,6 ms; de 2,5 a 4,5 veces | de 0,66 a 0,73 ms; de 2,2 a 2,6 veces |

- **La matriz de puntajes no hace falta.** Sin ella la atención es entre 3 y 5 veces más rápida y deja de
  ocupar 268 MB por secuencia.
- **Cada optimización ayuda donde manda.** En el prefill de 256, la lineal saca 14,9 ms, el LayerNorm 2,9
  y la atención 1,5. En el decode, quitar 36 lanzamientos saca 0,19 ms, casi tanto como la atención y
  el LayerNorm juntos.
- **Un paso de decode es ahora casi todo lanzar kernels.** Son 69 en 0,66 ms, 9,6 µs cada uno, y lanzar
  uno vacío cuesta 7,1. Optimizar más los kernels no lo va a mejorar: hay que lanzar menos o hacer más
  trabajo en cada lanzamiento, que es atender varias secuencias a la vez.
- **Las lineales vuelven a ser el 77 % del prefill,** pero de 3,1 ms y no de 22.

En total, desde la primera versión: el prefill de 256 tokens, 7,2 veces más rápido, y el decode, 3,4.

### Siguiente

- Elegir el token en la GPU y hacer un paso para varias secuencias a la vez.
- Cuadrados más chicos en `registers` para `fc2`, que con 256 filas es la operación más larga.

## 16. Elegir el próximo token: en la CPU o en la GPU

- **Fecha:** 2026-12-16
- **Benchmark:** `gpu_sampling_bench`
- **Máquina:** `rtx3060ti`
- **Datos:** [`gpu_sampling.csv`](../results/rtx3060ti/gpu_sampling.csv)
- **Figura:** [`gpu_sampling.png`](../results/rtx3060ti/gpu_sampling.png)

### Pregunta

Los logits quedan en la GPU. ¿Conviene bajarlos y elegir el token en la CPU, o elegirlo en la GPU y
bajar solo el token? ¿Cuánto cuestan la temperatura, top-k y top-p? ¿Hace falta ordenar todo el
vocabulario?

### Qué esperaba

Escrito antes de medir. En la CPU hay dos formas: ordenar los 1 024 tokens (`cpu_sorted`) o sacar los
más probables de un montículo hasta juntar los que hacen falta (`cpu_heap`). En la GPU, un bloque por
fila que ordena en la memoria compartida con una red bitónica: 55 pasadas con una barrera cada una.

- **Con una fila, en la CPU:** la exponencial de 1 024 logits son unos 5 µs y ordenar entre 30 y 60; el
  montículo, entre 8 y 15 con top-p y top-k, porque el modelo concentra la probabilidad en pocos
  tokens. Solo el más probable, menos de 1 µs.
- **El kernel de GPU:** entre 10 y 20 µs con una fila y casi lo mismo con 64, que son 64 bloques para
  38 multiprocesadores: entre 12 y 35.
- **El camino entero con una fila:** bajar 4 KB de logits y bajar un token cuestan lo mismo, unos 30 µs.
  La CPU gana con el más probable y empata o gana con top-p.
- **Con 64 filas:** la CPU con montículo necesita 64 veces más, entre 0,5 y 1 ms, y la GPU unos 90 µs
  contando las copias: entre 5 y 12 veces más rápida. El cruce, entre 4 y 16 filas.

### Cómo se midió

Con los logits del modelo entrenado sobre un texto que escribe él mismo, una fila por posición. Los
logits están en la GPU, como los deja el motor. Se comparan dos caminos enteros: bajar los logits y
elegir en la CPU con el montículo (`cpu_heap_e2e`), o subir los parámetros, elegir en la GPU y bajar los
tokens (`gpu_e2e`). Mediana de 20 corridas, dos corridas completas, se versiona la segunda. En la misma
corrida se comprueba que las tres formas eligen los mismos tokens.

### Resultado

La CPU y la GPU usan el mismo número al azar, que sale de la semilla y de la posición sin guardar
estado. En `gpu_sampling_test` eligieron el mismo token en 4 206 de 4 206 filas, con todos los modos.

| Modo | Filas | CPU, ordenando | CPU, montículo | Bajar logits y montículo | Kernel de GPU | GPU con sus copias |
|---|---:|---:|---:|---:|---:|---:|
| El más probable | 1 | 0,586 µs | 0,585 µs | 26,8 µs | 7,49 µs | 62,5 µs |
| El más probable | 4 | 2,38 µs | 2,39 µs | 31,5 µs | 7,53 µs | 62,1 µs |
| El más probable | 16 | 9,58 µs | 9,53 µs | 52,9 µs | 7,58 µs | 62,5 µs |
| El más probable | 64 | 38,3 µs | 38,1 µs | 128 µs | 7,45 µs | 62,5 µs |
| Temperatura | 1 | 27,2 µs | 77,9 µs | 111 µs | 61,6 µs | 127 µs |
| Temperatura | 4 | 192 µs | 344 µs | 374 µs | 61,6 µs | 127 µs |
| Temperatura | 16 | 789 µs | 1,36 ms | 1,45 ms | 61,9 µs | 126 µs |
| Temperatura | 64 | 3,17 ms | 5,44 ms | 5,55 ms | 66,5 µs | 129 µs |
| top-k = 40 | 1 | 20,3 µs | 7,14 µs | 36,3 µs | 34,4 µs | 101 µs |
| top-k = 40 | 4 | 167 µs | 39,1 µs | 65,1 µs | 34,4 µs | 97,6 µs |
| top-k = 40 | 16 | 698 µs | 225 µs | 263 µs | 35,5 µs | 97,2 µs |
| top-k = 40 | 64 | 2,80 ms | 911 µs | 997 µs | 38,6 µs | 101 µs |
| top-p = 0,9 | 1 | 24,7 µs | 13,9 µs | 42,4 µs | 33,5 µs | 96,1 µs |
| top-p = 0,9 | 4 | 192 µs | 83,7 µs | 100 µs | 34,4 µs | 101 µs |
| top-p = 0,9 | 16 | 758 µs | 330 µs | 366 µs | 35,2 µs | 100 µs |
| top-p = 0,9 | 64 | 3,04 ms | 1,47 ms | 1,48 ms | 37,9 µs | 101 µs |

![Tiempo de elegir el próximo token con top-p, en la CPU y en la GPU, según las filas](../results/rtx3060ti/gpu_sampling.png)

### Lo que salió mal

- **La PC comete errores al azar.** Una prueba que falla una vez y pasa las 19 siguientes, el compilador
  que se cae una vez, y 3 de 336 figuras con 4 u 8 píxeles cambiados. Los píxeles muestran un patrón:
  siempre el mismo byte de cada 8, en 8 palabras seguidas, que son una línea de cache. Dibujar lo mismo 400
  veces en un proceso da 400 veces lo mismo y ThreadSanitizer no ve carreras. Todo apunta a un chip de la
  memoria, aunque falta confirmarlo con una prueba de memoria. Desde ahora los scripts de verificación
  repiten lo que falla y lo informan, y solo cuenta como error del código lo que se repite.

### Conclusión

| Qué | Esperaba | Medí |
|---|---|---|
| CPU, una fila con top-p | ordenar, de 30 a 60 µs; montículo, de 8 a 15 | 24,7 y 13,9 µs |
| Kernel de GPU, de 1 a 64 filas | de 10 a 20 y de 12 a 35 µs | con top-p, de 33 a 38 µs; solo el más probable, 7,5 |
| Camino entero, una fila | la CPU empata o gana | gana la CPU: 42 µs contra 96 con top-p |
| Camino entero, 64 filas con top-p | la GPU, de 5 a 12 veces | 14,7 veces: 101 µs contra 1,48 ms |
| Cruce | entre 4 y 16 filas | justo en 4 con top-p; entre 4 y 16 con top-k |

- **Con una petición conviene la CPU; con un lote, la GPU.** El kernel tarda casi lo mismo con 1 fila que
  con 64, y lo que cuesta son las copias: unos 30 µs cada una. Cuando el paso de decode ya sube sus
  datos en una sola copia, la de los parámetros no se paga aparte.
- **No hace falta ordenar todo, salvo sin recortes.** Con top-k y top-p el montículo saca solo los que se
  usan y es entre 1,8 y 4,3 veces más rápido. Con temperatura sola hay que recorrer casi todo el
  vocabulario y ordenar de una vez gana.
- **Una fila repetida engaña a la medición en CPU.** Con una sola fila ordenar tarda 25 µs y con 64, 48 por
  fila. Mi explicación, sin comprobar, es que el procesador aprende los saltos de una entrada que se
  repite. El número que vale para el servidor es el de varias filas.
- **En la GPU lo más lento es la parte en serie.** Con temperatura sola, un hilo recorre los 1 024 tokens
  ya ordenados y el kernel pasa de 34 a 62 µs.

### Siguiente

- El paso de decode de varias secuencias, con el sampling dentro de la GPU.

## 17. Varias secuencias en un mismo paso de decode

- **Fecha:** 2026-12-16
- **Benchmark:** `gpu_batch_bench`
- **Máquina:** `rtx3060ti`
- **Datos:** [`gpu_batch.csv`](../results/rtx3060ti/gpu_batch.csv)
- **Figura:** [`gpu_batch.png`](../results/rtx3060ti/gpu_batch.png)

### Pregunta

Un paso de una sola secuencia es casi todo lanzar kernels. ¿Cuánto rinde hacer el paso de muchas a la
vez? ¿Cuántos tokens por segundo salen y cuánta memoria ocupan sus caches?

### Qué esperaba

Escrito antes de medir en la GPU. Las secuencias van en posiciones distintas y cada una tiene su KV
cache en otro lugar de la memoria. Las operaciones que miran el cache tienen un kernel nuevo, que
recibe por fila el puntero y la posición; las demás no distinguen de dónde viene cada fila. La
convolución y el historial se hacen en el mismo kernel, y el token se elige en la GPU. Son 64
lanzamientos por paso, con una secuencia o con 128.

- **Un paso con una secuencia:** entre 0,55 y 0,7 ms, como hasta ahora.
- **Con 16:** entre 0,65 y 0,9 ms. Las capas lineales con 16 filas tardan 16 µs en vez de 7,5.
- **Con 64:** entre 1,2 y 1,7 ms, o sea de 38 000 a 53 000 tokens por segundo, contra 1 500 a 1 800 de a
  una: entre 22 y 33 veces más.
- **Con 128:** entre 1,8 y 2,8 ms. Deja de ser gratis: el paso crece casi con las secuencias.
- **El contexto:** con 64 secuencias y 255 tokens, entre 10 y 40 % más que con 32.
- **Contra la CPU** en un hilo, unos 600 tokens por segundo: entre 60 y 90 veces con 64.
- **La memoria:** 3,2 MB por secuencia; 203 con 64.

### Cómo se midió

Con el modelo entrenado, secuencias que ya tienen 32 o 255 tokens y un paso para todas, eligiendo el
token con top-p = 0,9. Se compara con hacer un paso por secuencia con el mismo motor, y con un hilo de
CPU, que es como la CPU rinde más en decode y que aquí no incluye elegir el token. Mediana de 20 corridas,
dos corridas completas, se versiona la segunda.

### Resultado

| Contexto | Secuencias | Un paso | Tokens/s | Tokens/s, de a una | Contra de a una | Contra la CPU | KV caches |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 1 | 715 µs | 1 399 | 1 332 | 1,05 | 2,20 | 3 MB |
| 32 | 2 | 690 µs | 2 900 | 1 354 | 2,14 | 4,56 | 6 MB |
| 32 | 4 | 706 µs | 5 666 | 1 374 | 4,12 | 8,91 | 13 MB |
| 32 | 8 | 779 µs | 10 265 | 1 358 | 7,56 | 16,14 | 25 MB |
| 32 | 16 | 858 µs | 18 643 | 1 366 | 13,64 | 29,31 | 51 MB |
| 32 | 32 | 983 µs | 32 545 | 1 336 | 24,35 | 51,17 | 101 MB |
| 32 | 64 | 1,48 ms | 43 172 | 1 343 | 32,14 | 67,88 | 203 MB |
| 32 | 128 | 2,05 ms | 62 448 | 1 363 | 45,83 | 98,19 | 405 MB |
| 255 | 1 | 742 µs | 1 348 | 1 258 | 1,07 | 2,69 | 3 MB |
| 255 | 2 | 753 µs | 2 657 | 1 272 | 2,09 | 5,31 | 6 MB |
| 255 | 4 | 782 µs | 5 115 | 1 263 | 4,05 | 10,23 | 13 MB |
| 255 | 8 | 831 µs | 9 626 | 1 261 | 7,63 | 19,24 | 25 MB |
| 255 | 16 | 897 µs | 17 840 | 1 258 | 14,18 | 35,66 | 51 MB |
| 255 | 32 | 1,19 ms | 26 832 | 1 258 | 21,33 | 53,64 | 101 MB |
| 255 | 64 | 1,99 ms | 32 181 | 1 252 | 25,70 | 64,33 | 203 MB |
| 255 | 128 | 2,92 ms | 43 813 | 1 257 | 34,85 | 87,59 | 405 MB |

![Tiempo de un paso de decode según cuántas secuencias avanzan juntas, contra hacerlas de a una](../results/rtx3060ti/gpu_batch.png)

`gpu_engine_test` hace avanzar juntas tres secuencias de distinto largo, saca una por la mitad y compara los
logits de cada una con los de la CPU.

### Conclusión

| Qué | Esperaba | Medí |
|---|---|---|
| Un paso con una secuencia | de 0,55 a 0,7 ms | 715 µs con contexto 32 y 742 µs con 255 |
| Con 16 | de 0,65 a 0,9 ms | 858 µs y 897 µs |
| Con 64 | de 1,2 a 1,7 ms; de 38 000 a 53 000 tokens/s | 1,48 ms y 1,99 ms; 43 172 y 32 181 tokens/s |
| Con 128 | de 1,8 a 2,8 ms | 2,05 ms y 2,92 ms |
| 64 secuencias, de 32 a 255 de contexto | de 10 a 40 % más | 34 % más |
| Contra un hilo de CPU, con 64 | de 60 a 90 veces | 67,88 y 64,33 |
| Memoria con 64 | 203 MB | 203 MB |

- **Hasta 16 secuencias el lote es casi gratis.** El paso de 16 tarda solo 20 % más que el de una: el tiempo
  es lanzar kernels, y se lanzan los mismos. De 16 a 128 el paso empieza a crecer, pero con 128 todavía
  rinde más que con 64.
- **El contexto pesa más cuanto más grande es el lote.** Con una secuencia, pasar de 32 a 255 tokens agrega
  4 %; con 128, 43 %. Las capas lineales comparten los pesos entre todas las filas, pero en la atención
  cada secuencia lee sus propias claves y valores: ahí el lote no ahorra lecturas.
- **La memoria no es el límite con este modelo.** 128 secuencias ocupan 405 MB de los 8 GB de la tarjeta. Cada
  cache reserva el contexto entero aunque la secuencia sea corta.
- **Dos estimaciones quedaron cortas:** el paso de una secuencia y el de 128 con el contexto lleno tardan
  algo más de lo que había puesto como máximo.

### Siguiente

- Un servidor que llene ese lote con las peticiones de muchos clientes.

## 18. Lo que agrega el servidor, sin el modelo

- **Fecha:** 2026-12-16
- **Benchmark:** `server_overhead_bench`
- **Máquina:** `rtx3060ti`
- **Datos:** [`server_overhead.csv`](../results/rtx3060ti/server_overhead.csv)
- **Figura:** [`server_overhead.png`](../results/rtx3060ti/server_overhead.png)

### Pregunta

El servidor pone una cola, un hilo planificador, promesas y contadores entre el cliente y el motor.
¿Cuánto tiempo agrega todo eso? ¿Y cuánto cambia llevar las métricas con atómicos o con un mutex?

### Qué esperaba

Escrito antes de medir. El modelo se reemplaza por uno que contesta al instante, así que todo el tiempo
es del servidor.

- **Un contador, un hilo:** 5 ns con un atómico y de 15 a 25 con un mutex.
- **El mismo contador desde 16 hilos:** los dos empeoran, porque la línea de cache viaja de un núcleo a
  otro: entre 15 y 40 ns por suma con el atómico y entre 50 y 150 con el mutex. Con un contador por hilo,
  que se suma al leer, menos de 1 ns.
- **Una petición de ida y vuelta:** entre 10 y 40 µs. Son dos hilos que se despiertan, el planificador y el
  cliente.
- **64 peticiones de golpe:** entre 1 y 3 µs cada una, porque el planificador ya está despierto.
- **Un paso, sin contar el modelo:** menos de 0,5 µs con una petición activa y entre 3 y 8 con 64. Contra
  los 0,66 ms del paso más corto en la GPU, menos del 1 %.
- **Las métricas en el servidor real:** casi da lo mismo cuál se use. Los tokens los cuenta un solo hilo, y
  con 64 por paso son 0,3 µs con atómicos y 1,5 con un mutex.

### Cómo se midió

Todo en la CPU. Para los contadores, de 1 a 16 hilos suman uno tantas veces como haga falta para que la corrida
dure 2 ms, y al final se comprueba que no se perdió ninguna suma. Para el servidor se usa el de verdad, con
un modelo que contesta siempre el mismo token sin calcular nada: peticiones que terminan en el primer token,
para la ida y vuelta, y peticiones de 2 000 tokens, para el paso. Mediana de 20 corridas, dos corridas
completas, se versiona la segunda.

### Resultado

Lo que tarda una suma en el contador, repartiendo el tiempo entre las de todos los hilos:

| Hilos | Atómico | Mutex | Uno por hilo |
|---:|---:|---:|---:|
| 1 | 3,5 ns | 9,8 ns | 2,0 ns |
| 2 | 6,2 ns | 26 ns | 1,0 ns |
| 4 | 6,4 ns | 26 ns | 0,53 ns |
| 8 | 6,7 ns | 36 ns | 0,29 ns |
| 16 | 8,0 ns | 37 ns | 0,30 ns |

Y el servidor. La última columna compara con el paso de decode medido en la entrada 17, con 32 tokens de contexto:

| Peticiones a la vez | Ida y vuelta, por petición | Trabajo del planificador en un paso | Ese paso en la GPU | Parte del servidor |
|---:|---:|---:|---:|---:|
| 1 | 53 µs | 0,099 µs | 715 µs | 0,014 % |
| 4 | 15 µs | 0,17 µs | 706 µs | 0,024 % |
| 16 | 3,9 µs | 0,46 µs | 858 µs | 0,053 % |
| 64 | 1,2 µs | 1,7 µs | 1 482 µs | 0,12 % |

![Tiempo de que cada hilo sume una vez en el contador de métricas, con un atómico, con un mutex y con un contador por hilo](../results/rtx3060ti/server_overhead.png)

### Lo que salió mal

- **La primera medición tardaba diez minutos en vez de segundos.** El benchmark dividía por los 2 000 pasos antes de
  decidir cuántas repeticiones hacían falta, así que cada corrida duraba unos 6 segundos. Ahora divide al final.
- **Una prueba no veía una fuga.** Con errores puestos a propósito en el servidor, no devolver el lugar de una
  petición cuando falla un paso pasaba sin que nadie lo notara: fallaba uno solo y quedaba otro lugar. Ahora
  fallan más pasos que lugares, y los 23 errores puestos a propósito se detectan.

### Conclusión

| Qué | Esperaba | Medí |
|---|---|---|
| Una suma, un hilo | 5 ns con atómico; de 15 a 25 con mutex | 3,5 y 9,8 ns |
| Una suma, 16 hilos | de 15 a 40 ns y de 50 a 150 | 8,0 y 37 ns |
| Un contador por hilo | menos de 1 ns con 16 hilos | 0,30 ns |
| Ida y vuelta de una petición | de 10 a 40 µs | 53 µs |
| 64 peticiones de golpe | de 1 a 3 µs cada una | 1,2 µs |
| Un paso con 1 y con 64 activas | menos de 0,5 µs; de 3 a 8 | 0,099 y 1,7 µs |

- **El servidor no se nota al lado del modelo.** Con 64 peticiones, el planificador agrega 1,7 µs a un paso de
  1 482: el 0,12 %.
- **Lo caro parece ser despertar a un hilo dormido.** Una petición sola tarda 53 µs en ir y volver, más de lo que
  esperaba. El trabajo en sí es poco: si llegan 64 juntas cuesta 1,2 µs cada una. La diferencia la atribuyo a
  que el sistema despierte al planificador y después al cliente. Nadie gira esperando, y por eso se paga.
- **Con varios hilos, el mutex cuesta entre 4 y 5,3 veces más que el atómico.** Y aun el atómico empeora: la línea de
  cache viaja entre núcleos. Un contador por hilo no tiene ese problema.
- **En este servidor la diferencia no importa.** Los tokens los cuenta un solo hilo: 64 por paso son
  0,22 µs con atómicos y 0,63 con un mutex. Se eligieron los atómicos porque quien lee
  las métricas nunca detiene al planificador.

### Siguiente

- Medir el servidor con el modelo de verdad: tokens por segundo y espera de cada cliente.

## 19. El servidor con muchos clientes

- **Fecha:** 2026-12-16
- **Benchmark:** `server_bench`
- **Máquina:** `rtx3060ti`
- **Datos:** [`server.csv`](../results/rtx3060ti/server.csv)
- **Figura:** [`server.png`](../results/rtx3060ti/server.png)

### Pregunta

Con el modelo de verdad, ¿cuántos tokens por segundo entrega el servidor según cuántos clientes hay y
cuántos lugares tiene el lote? ¿Cuánto espera cada cliente, y en qué? ¿Cuánto aporta que las peticiones
entren y salgan entre pasos, en lugar de esperar a que termine el lote entero?

### Qué esperaba

Escrito antes de medir. Cada cliente manda una petición, espera la respuesta y manda la siguiente. Piden
entre 16 y 112 tokens, 64 en promedio, con prompts de una frase y top-p = 0,9. La cuenta sale de dos
números ya medidos: el paso según el tamaño del lote (entrada 17) y el prefill de un prompt corto, unos
0,8 ms, que se hace de a uno y detiene a los demás.

- **Un cliente:** entre 1 100 y 1 300 tokens por segundo, lo mismo que sin servidor.
- **Cuatro:** entre 4 200 y 5 000.
- **16 clientes y 16 lugares:** entre 12 000 y 15 000. El paso solo daría 18 600: el resto se va en los
  prefill de las que entran.
- **64 clientes y 64 lugares:** entre 22 000 y 30 000, con un tercio del tiempo en prefill.
- **64 clientes con menos lugares:** un lugar, unos 1 200 tokens por segundo; 4, unos 4 700; 16, lo mismo
  que con 16 clientes. Lo que cambia es la espera: con 16 lugares, tres cuartos del tiempo total es cola.
- **La latencia con 16 clientes:** la mitad de las respuestas en menos de 75 ms y el 95 % en menos de 130.
  El primer token, en menos de 5 ms para la mitad.
- **Esperar al lote entero:** entre 1,3 y 1,7 veces menos tokens por segundo, porque el lote dura lo que su
  respuesta más larga.
- **El mismo servidor con el motor de CPU:** entre 500 y 650 tokens por segundo con cualquier cantidad de
  clientes, porque hace las peticiones del paso una tras otra.

### Cómo se midió

Con el modelo entrenado. La petición número *i* es siempre la misma, la mande quien la mande: uno de siete
prompts de entre 8 y 17 palabras, un largo al azar entre 16 y 112 tokens y su semilla. Los clientes toman la próxima de una
lista común. Cada corrida atiende entre 64 y 1 024 peticiones, y de cada una salen los tokens por segundo y
los percentiles de esa corrida. Mediana de 10 corridas tras 1 de calentamiento, dos corridas completas, se versiona la
segunda. Las peticiones pueden terminar antes si el modelo cierra el cuento.

### Resultado

Con un lugar para cada cliente. Los tiempos están en milisegundos, desde que el cliente llama a `submit`:

| Clientes | Lugares | Tokens/s | Cola, mitad | Primer token, mitad | Primer token, 95 % | Total, mitad | Total, 95 % |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 422 | 0,045 | 0,88 | 1,02 | 30,7 | 68,3 |
| 4 | 4 | 4 757 | 0,71 | 1,55 | 2,44 | 37,7 | 82,0 |
| 16 | 16 | 13 550 | 0,88 | 1,74 | 3,38 | 54,4 | 116 |
| 64 | 64 | 23 056 | 3,11 | 3,92 | 12,2 | 122 | 272 |

Con 64 clientes y menos lugares:

| Clientes | Lugares | Tokens/s | Cola, mitad | Primer token, mitad | Primer token, 95 % | Total, mitad | Total, 95 % |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 1 422 | 2 141 | 2 142 | 2 284 | 2 178 | 2 314 |
| 64 | 4 | 5 012 | 574 | 574 | 624 | 611 | 669 |
| 64 | 16 | 13 632 | 168 | 169 | 184 | 215 | 287 |
| 64 | 64 | 23 056 | 3,11 | 3,92 | 12,2 | 122 | 272 |

![Cuánto espera cada respuesta con 64 clientes, según los lugares del lote](../results/rtx3060ti/server.png)

Si las peticiones entraran y salieran todas juntas:

| Clientes | Entran y salen entre pasos | Esperan al lote entero | Diferencia |
|---:|---:|---:|---:|
| 4 | 4 757 | 3 133 | 1,52 veces |
| 16 | 13 550 | 8 396 | 1,61 veces |
| 64 | 23 056 | 18 479 | 1,25 veces |

El mismo servidor con el motor de CPU en un hilo:

| Clientes | GPU, tokens/s | CPU, tokens/s | Diferencia |
|---:|---:|---:|---:|
| 1 | 1 422 | 554 | 2,6 veces |
| 16 | 13 550 | 546 | 25 veces |

### Lo que salió mal

- **La primera carga de prueba medía el final.** Cada cliente tenía sus peticiones fijas y con 64 clientes eran solo 4 para
  cada uno. El lote pasaba buena parte del tiempo vaciándose: 35 activas en promedio de 64 lugares, y 20 003 tokens por
  segundo. Con una lista común y 1 024 peticiones son 58 activas. Esa primera medición se descartó.

### Conclusión

| Qué | Esperaba, tokens/s | Medí |
|---|---|---|
| 1 cliente | de 1 100 a 1 300 | 1 422 |
| 4 clientes | de 4 200 a 5 000 | 4 757 |
| 16 clientes y 16 lugares | de 12 000 a 15 000 | 13 550 |
| 64 clientes y 64 lugares | de 22 000 a 30 000 | 23 056 |
| 64 clientes con 1, 4 y 16 lugares | 1 200, 4 700 y como con 16 clientes | 1 422, 5 012 y 13 632 |
| Motor de CPU | de 500 a 650 | 554 con 1 cliente y 546 con 16 |

| Qué | Esperaba | Medí |
|---|---|---|
| 16 clientes: la mitad de las respuestas | menos de 75 ms | 54,4 ms |
| 16 clientes: el 95 % | menos de 130 ms | 116 ms |
| 16 clientes: el primer token de la mitad | menos de 5 ms | 1,74 ms |
| 64 clientes y 16 lugares: parte del total en la cola | tres cuartos | 78 % |
| Esperar al lote entero | de 1,3 a 1,7 veces menos | 1,52, 1,61 y 1,25 con 4, 16 y 64 |

- **Agrupar peticiones de clientes distintos es lo que hace rendir a la GPU.** De 1 a 16 clientes los tokens por segundo se
  multiplican por 9,5, y la mitad de las respuestas pasa de 30,7 a 54,4 ms. Con un solo cliente la GPU le gana a
  la CPU por 2,6 veces; con 16, por 25.
- **Con 64, cada cliente espera más.** El servidor entrega 1,7 veces más que con 16, pero la respuesta típica tarda 2,2 veces más.
  Entre atender más y contestar antes hay que elegir, y se elige con la cantidad de lugares.
- **Pocos lugares no frenan a la GPU: frenan al que espera.** Con 64 clientes y 16 lugares salen los mismos tokens por segundo que con 16
  clientes, y el 78 % del tiempo de cada respuesta es cola.
- **Dejar entrar y salir entre pasos vale entre 1,25 y 1,61 veces.** Si no, el lote dura lo que su respuesta más larga y los demás lugares
  quedan vacíos.
- **Con 64, el 40 % del tiempo son prefill.** Cada petición que entra hace el suyo sola, en 0,83 ms, y las demás la esperan.
  Una respuesta media tiene 47,7 tokens, así que son 17,4 µs de los 43,4 que cuesta cada token. Lo que queda da 1,54 ms por
  paso, que concuerda con los 1,48 a 1,99 de la entrada 17. Con 16 clientes la parte de los prefill es el 24 %.

### Siguiente

- Hacer juntos los prefill de las peticiones que entran en la misma vuelta.
- Comparar con el lazo de generación de PyTorch, que es lo que pide el renglón S7 del enunciado.

## 20. El tokenizador con varios hilos

- **Fecha:** 2026-12-16
- **Benchmark:** `bpe_threads_bench`
- **Máquina:** `rtx3060ti`
- **Datos:** [`bpe_threads.csv`](../results/rtx3060ti/bpe_threads.csv)
- **Figura:** [`bpe_threads.png`](../results/rtx3060ti/bpe_threads.png)

### Pregunta

Aprender 768 merges del corpus tarda 20 segundos en un hilo, y tres cuartos se van en contar pares.
¿Cuánto se gana con los 16 hilos de la CPU? ¿Y al codificar el corpus entero?

### Qué esperaba

Escrito antes de medir. Para aprender, el texto se corta en tantos pedazos como hilos y cada uno conserva el
suyo hasta el final: los pedazos se acortan en su lugar y nunca se juntan, así que no hace falta copiar el
texto en cada merge. Cada hilo cuenta en su propia tabla y después cada uno suma un grupo de filas de todas
las tablas y busca ahí el par más frecuente. Para codificar, el texto se corta entre cuentos, que no
comparten ningún par, y cada bloque se codifica por su cuenta.

- **Aprender 768 merges con 8 hilos:** entre 3,5 y 5 s, de 4 a 6 veces más rápido. Contar es leer y sumar en una
  tabla, y con 8 hilos las tablas ya no entran juntas en la caché L3.
- **Con 16:** entre 3 y 4,5 s. Dos hilos por núcleo ayudan poco.
- **La versión con hilos, pero con uno solo:** entre 0 y 10 % más rápida que la de siempre, porque su tabla
  tiene el tamaño del vocabulario de ese momento y no el del final.
- **Elegir el par** es lo único que crece con los hilos, porque hay más tablas que sumar: de 0,6 s en total a
  entre 0,3 y 0,8, pero de un total mucho menor.
- **Codificar el corpus con 16 hilos:** de 4 MB/s a entre 30 y 45.
- **Codificar por bloques en un hilo:** entre 0 y 30 % más rápido que el texto entero, porque un bloque entra en la
  caché y las 768 pasadas no vuelven a la memoria.

### Cómo se midió

Sobre el corpus entero, con 1, 2, 4, 8 y 16 hilos en un procesador de 8 núcleos. Mediana de 5 corridas tras 1 de
calentamiento, porque cada una tarda hasta 24 segundos; dos corridas completas, se versiona la segunda. En la misma corrida se
comprueba que los merges y los tokens son los mismos que con un hilo. El reparto por pasos sale de una corrida aparte.

### Resultado

| Hilos | Aprender 768 merges | Contra un hilo | Codificar el corpus | Contra un hilo |
|---:|---:|---:|---:|---:|
| 1, sin repartir | 23,9 s | 1 | 5,08 MB/s | 1 |
| 1 | 23,6 s | 1,01 | 4,24 MB/s | 0,83 |
| 2 | 12,3 s | 1,95 | 8,07 MB/s | 1,59 |
| 4 | 6,79 s | 3,53 | 12,9 MB/s | 2,54 |
| 8 | 4,76 s | 5,02 | 23,0 MB/s | 4,54 |
| 16 | 4,87 s | 4,92 | 37,3 MB/s | 7,35 |

En qué se va el tiempo de aprender:

| Hilos | Contar | Elegir | Reemplazar |
|---:|---:|---:|---:|
| 1 | 19,1 s | 0,248 s | 4,19 s |
| 2 | 9,86 s | 0,199 s | 2,20 s |
| 4 | 5,31 s | 0,227 s | 1,30 s |
| 8 | 3,05 s | 0,533 s | 1,07 s |
| 16 | 2,93 s | 1,08 s | 0,826 s |

![Tiempo de aprender 768 merges y de codificar el corpus, según los hilos](../results/rtx3060ti/bpe_threads.png)

Los merges y los tokens son byte a byte los del modelo entrenado, con cualquier cantidad de hilos.

### Lo que salió mal

- **Codificar por bloques en un hilo es más lento, no más rápido.** Esperaba ganar porque un bloque entra en la caché, y fue un
  20 % más lento. Una prueba aparte con varios tamaños, en MB/s:

| Hilos | 4 KB | 16 KB | 64 KB | 256 KB | 1 MB | Uno por hilo |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,60 | 4,17 | 3,80 | 3,91 | 4,59 | 5,14 |
| 8 | 23,8 | 23,1 | 22,2 | 19,9 | 20,1 | 24,6 |
| 16 | 39,0 | 38,8 | 36,5 | 32,1 | 21,8 | 32,5 |

  Con un hilo conviene el texto entero; con 16, los bloques chicos. Tiene sentido: las 768 pasadas leen 13,9 GB en total, que en un
  hilo son 3,2 GB/s de los 17 que puede leer (entrada 10). La memoria no era lo que frenaba. Al ritmo de 16 hilos serían cerca de
  23 de los 27 que da la memoria entre todos, y ahí sí conviene no salir de la caché. Se dejó en 16 KB, que es casi lo mejor cuando
  se usan todos.
- **El entrenamiento de un hilo midió 23,9 s, y en la entrada 2 había medido 20,5.** Desde entonces cambiaron las opciones del
  compilador (entrada 9). No busqué cuál es la causa: aquí todo se compara con el número de la misma corrida.

### Conclusión

| Qué | Esperaba | Medí |
|---|---|---|
| Aprender 768 merges con 8 hilos | de 3,5 a 5 s, de 4 a 6 veces | 4,76 s, 5,0 veces |
| Con 16 | de 3 a 4,5 s | 4,87 s: igual o peor que con 8 |
| La versión con hilos usando uno solo | de 0 a 10 % más rápida | 1 % |
| Elegir el par, en total | de 0,3 a 0,8 s | 0,53 s con 8 hilos y 1,1 con 16 |
| Codificar el corpus con 16 hilos | de 30 a 45 MB/s | 37,3 |
| Codificar por bloques en un hilo | de 0 a 30 % más rápido | 20 % más lento |

- **Aprender deja de mejorar en 8 hilos, que son los núcleos que hay.** Reemplazar todavía gana un poco con 16, pero contar no. Lo atribuyo
  a las tablas: cada hilo cuenta en la suya, que llega a 4 MB, y 16 suman 64 MB cuando la caché L3 tiene 32. Sumarlas para elegir tarda el
  doble que con 8. Con 256 merges, donde las 16 juntas no pasan de 16 MB, aprender tarda 1,06 s.
- **Reemplazar sí escala**, porque cada hilo acorta su propio pedazo y no se junta nada entre merge y merge: de 4,19 a 0,83 s.
- **Codificar escala mejor que aprender**, 7,4 veces con 16 hilos. Los cuentos son independientes: los hilos no se esperan hasta el final.
- **El problema es volver a contar todo en cada merge.** Un merge cambia pocos pares, y casi todo lo que se cuenta ya se sabía.

### Siguiente

- El tokenizador en la GPU, también con una forma que corrija la tabla en lugar de volver a contar.

## 21. El tokenizador en la GPU

- **Fecha:** 2026-12-16
- **Benchmark:** `gpu_bpe_bench`
- **Máquina:** `rtx3060ti`
- **Datos:** [`gpu_bpe.csv`](../results/rtx3060ti/gpu_bpe.csv)
- **Figura:** [`gpu_bpe.png`](../results/rtx3060ti/gpu_bpe.png)

### Pregunta

¿Cuánto tarda la GPU en aprender los 768 merges del corpus, y qué parte del tokenizador conviene llevar ahí? ¿Desde
qué tamaño de texto conviene codificar en la GPU?

### Qué esperaba

Escrito antes de medir en la GPU. Cada merge elige el par más frecuente con una reducción sobre la tabla y después
reescribe el texto sin huecos: cada bloque de hilos cuenta cuántos tokens le quedan, una suma de prefijos dice dónde
empieza cada bloque y otra pasada escribe. Hay dos formas de tener la tabla al día. La directa la borra y vuelve a contar
todo el texto con sumas atómicas, como en la CPU. La otra cuenta una sola vez, y en cada merge corrige solo los pares
que cambiaron, que son los vecinos de cada fusión.

- **Volviendo a contar:** entre 3 y 9 ms por merge, de 2,5 a 7 s en total. Son 9 millones de sumas atómicas en promedio, y
  muchas caen en los mismos contadores.
- **Corrigiendo los vecinos:** entre 0,3 y 0,6 ms por merge, de 0,25 a 0,5 s en total: entre 40 y 80 veces más rápido que los
  20,5 s de un hilo de CPU.
- **Elegir el par** pasa a ser una parte grande: recorrer un millón de contadores son unos 50 µs, y con los lanzamientos y la
  copia del resultado, cerca de 100.
- **Codificar el corpus:** entre 0,1 y 0,25 s, de 90 a 220 MB/s. Es el mismo reemplazo, sin la tabla.
- **Codificar un prompt** de 256 bytes: unos 30 ms contra 0,07 en la CPU, porque son 768 merges y cada uno lanza tres kernels
  aunque no haya casi nada que hacer. La GPU conviene desde unos 100 KB.

### Cómo se midió

Sobre el corpus entero, 22,1 MB. Los tiempos son de punta a punta: incluyen pedir la memoria, copiar el texto a la GPU y, al
codificar, traer los tokens. Mediana de 10 corridas tras 1 de calentamiento, dos corridas completas, se versiona la segunda. La CPU
con 16 hilos se mide en la misma corrida. Se comprueba que los merges y los tokens son los de la CPU.

### Resultado

Aprender:

| Merges | CPU, 16 hilos | GPU, volviendo a contar | GPU, corrigiendo la tabla |
|---:|---:|---:|---:|
| 256 | 1,05 s | 0,376 s | 0,239 s |
| 512 | 2,44 s | 0,589 s | 0,378 s |
| 768 | 4,85 s | 0,820 s | 0,529 s |

En qué se va el tiempo con 768 merges, en una corrida aparte que espera a la GPU después de cada paso:

|  | Contar | Elegir | Reemplazar |
|---:|---:|---:|---:|
| Volviendo a contar | 0,35 s | 0,076 s | 0,37 s |
| Corrigiendo la tabla | 0,0030 s | 0,089 s | 0,39 s |

Codificar con 768 merges:

| Texto | CPU, un hilo | CPU, 16 hilos | GPU |
|---:|---:|---:|---:|
| 256 bytes | 5,0 MB/s | 5,1 MB/s | 0,0049 MB/s |
| 2 KB | 5,4 MB/s | 5,1 MB/s | 0,039 MB/s |
| 16 KB | 4,2 MB/s | 4,0 MB/s | 0,27 MB/s |
| 128 KB | 4,0 MB/s | 22,1 MB/s | 1,8 MB/s |
| 1 MB | 4,4 MB/s | 35,1 MB/s | 14,0 MB/s |
| 8 MB | 5,1 MB/s | 37,0 MB/s | 44,6 MB/s |
| el corpus, 22,1 MB | 5,1 MB/s | 36,8 MB/s | 51,5 MB/s |

![Tiempo de codificar un texto según su tamaño, en la CPU y en la GPU](../results/rtx3060ti/gpu_bpe.png)

### Lo que salió mal

- **Una condición de más en el kernel.** Al poner errores a propósito, quitarle una condición no cambiaba ningún resultado: evitaba restar un
  par que de todos modos se pone en cero después. Se sacó.
- **La PC se reinició sola minutos después de medir**, con un error de memoria de Windows. Se suma a lo que cuenta la entrada 16. Los
  merges y los tokens se comparan con los de la CPU en la misma corrida, y las dos corridas completas coinciden.

### Conclusión

| Qué | Esperaba | Medí |
|---|---|---|
| 768 merges volviendo a contar | de 2,5 a 7 s | 0,820 s |
| 768 merges corrigiendo la tabla | de 0,25 a 0,5 s | 0,529 s |
| Contra un hilo de CPU | de 40 a 80 veces | 45 veces |
| Elegir el par | cerca de 100 µs por merge | 116 µs |
| Codificar el corpus | de 90 a 220 MB/s | 51,5 |
| Codificar 256 bytes | unos 30 ms | 52 ms, contra 0,051 en la CPU |
| Desde dónde conviene la GPU | unos 100 KB | entre 128 KB y 1 MB contra un hilo; entre 1 y 8 MB contra 16 |

- **Aprender conviene en la GPU.** 0,529 s contra 23,9 en un hilo y 4,85 con 16: 45 y 9,2 veces más rápido. Parte de eso es el algoritmo,
  porque la CPU vuelve a contar en cada merge. Haciendo las dos lo mismo, la GPU es 5,9 veces más rápida que los 16 hilos.
- **Las sumas atómicas son mucho más rápidas de lo que pensaba.** Contar todo en cada merge son 7 000 millones de sumas en
  0,35 s, unas 20 por nanosegundo, aunque muchas caen en los mismos contadores. Por eso corregir la tabla en lugar de volver a
  contar ahorra 35 % y no las diez veces que esperaba.
- **Ahora manda reescribir el texto**, con 81 % del tiempo. Son dos pasadas sobre el texto en cada merge, aunque al final un merge cambie
  muy pocos lugares.
- **Codificar un prompt en la GPU no tiene sentido.** Son 768 merges y cada uno lanza tres kernels y trae la longitud nueva: 68 µs por merge aunque
  no haya nada que hacer. El servidor codifica en la CPU, en el hilo del cliente.
- **Codificar el corpus en la GPU gana por poco**, 1,4 veces contra 16 hilos. Las dos hacen las mismas 768 pasadas.

### Siguiente

- No reescribir los tramos del texto donde el merge no cambia nada.
- Codificar por palabras o por cuentos con una tabla de merges, en lugar de una pasada por merge.
- La comparación con `tokenizers` de Hugging Face, que pide el enunciado.

## 22. Los modelos grandes

- **Fecha:** 2026-12-16
- **Benchmark:** `scale_bench`
- **Máquina:** `rtx3060ti`
- **Datos:** [`scale.csv`](../results/rtx3060ti/scale.csv) y [`scale_first.csv`](../results/rtx3060ti/scale_first.csv)
- **Figuras:** [`scale_prefill.png`](../results/rtx3060ti/scale_prefill.png) y [`scale_decode.png`](../results/rtx3060ti/scale_decode.png)

### Pregunta

Hasta aquí todo se midió con un modelo de 5 millones de parámetros, donde un paso de decode es casi todo lanzar
kernels. ¿Qué pasa con los tamaños del enunciado, hasta `d_model` 1 024, 12 capas y 2 048 posiciones, que son 154
millones? ¿Cuánto gana ahí la GPU, qué la limita, y cuánto ayudan la ventana y el lote?

### Qué esperaba

Escrito antes de medir en la GPU. La cuenta usa los kernels de las entradas 14 y 15. Una capa con 2 048 filas son 25 800
millones de productos en las cuatro matrices, a 1,15 ps cada uno, más 13,6 ms de atención.

- **Prefill de 2 048 tokens:** unos 44 ms por capa, entre 0,5 y 0,65 s en total. La primera versión, unos 5 s.
- **Contra la CPU con 16 hilos:** entre 9 y 13 veces. La CPU tardaría unos 6 s.
- **Prefill de 512, 128 y 32 tokens:** de 90 a 130 ms, de 20 a 35 y de 15 a 30. Los dos últimos casi iguales, porque con pocas
  filas `registers` tarda lo mismo.
- **Un token más, con el contexto lleno:** entre 2,5 y 3,5 ms. Deja de ser lanzar kernels y pasa a ser leer: son 618 MB de pesos
  y, a los 412 GB/s de la entrada 1, no puede bajar de 1,5 ms.
- **La CPU en ese paso:** entre 45 y 55 ms en un hilo, y entre 20 y 30 con varios. Aquí los hilos sí ayudan, porque cada operación
  dura mucho más que despertarlos.
- **16 secuencias a la vez:** entre 15 y 25 ms por paso, o sea solo entre 2 y 3 veces más tokens por segundo que una. Con el modelo
  chico eran 14. Lo que el lote ahorraba eran lanzamientos, y aquí casi no pesan.
- **Los KV caches:** 202 MB por secuencia, 3,2 GB con 16. Con 64 no entrarían en la tarjeta.
- **La ventana de 128, en el prefill de 2 048:** la atención baja de 13,6 a 1,6 ms por capa, un 25 % menos en total. En el decode, menos
  de 10 %.
- **Según el tamaño:** con el doble de `d_model` el prefill tarda cerca de 4 veces más, y con el doble de capas, 2.

### Cómo se midió

El modelo principal, de 1 024 x 12, lo exportó PyTorch; los otros tamaños se crean con pesos del mismo tipo. Los tiempos incluyen
subir los tokens y bajar los logits, que se comparan con los de la CPU en la misma corrida. Mediana de 10 corridas tras 1 de
calentamiento, dos corridas completas, se versiona la segunda. La CPU directa, que tarda minutos, se midió una sola vez por corrida.

La GPU se midió dos veces. La primera vez, en `scale_first.csv`, con la tarjeta caliente; de ahí salen solo los tiempos de CPU. Los de GPU son de
`scale.csv`, dejándola enfriar. El motivo está en «Lo que salió mal».

### Resultado

Antes de medir se comprobó en la GPU que el motor da lo mismo que PyTorch: con cuatro modelos, 804 de 804 tokens con la primera
versión de los kernels y 804 de 804 con los optimizados, y 2,5 · 10⁻⁶ de error relativo como mucho. En la CPU, 1 005 de 1 005 con cinco.

El tiempo hasta el primer token, con 154 millones de parámetros:

| Tokens | CPU directa, un hilo | Mejor CPU | GPU, primera versión | GPU optimizada | Contra la CPU | Por token |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 3,60 s | 105 ms | 93,0 ms | 26,2 ms | 4,0 | 819 µs |
| 128 | 14,1 s | 288 ms | 499 ms | 27,6 ms | 10,4 | 216 µs |
| 512 | 56,8 s | 1,18 s | 2,64 s | 95,4 ms | 12,4 | 186 µs |
| 2 048 | 241 s | 5,97 s | 12,4 s | 485 ms | 12,3 | 237 µs |

![Tiempo hasta el primer token del modelo de 154 millones de parámetros, según el largo del prompt](../results/rtx3060ti/scale_prefill.png)

Un token más:

| Contexto | CPU, un hilo | Mejor CPU | GPU, primera versión | GPU optimizada | Contra la CPU |
|---:|---:|---:|---:|---:|---:|
| 32 | 36,8 ms | 36,8 ms, 1 hilo | 15,4 ms | 2,38 ms | 15,4 |
| 128 | 37,9 ms | 37,9 ms, 1 hilo | 15,6 ms | 2,46 ms | 15,4 |
| 512 | 41,8 ms | 40,5 ms, 8 hilos | 16,2 ms | 2,88 ms | 14,1 |
| 2 047 | 59,6 ms | 48,1 ms, 8 hilos | 21,0 ms | 4,56 ms | 10,6 |

![Tiempo de generar un token con el modelo de 154 millones de parámetros, según el contexto](../results/rtx3060ti/scale_decode.png)

Varias secuencias en un paso, con el contexto lleno y eligiendo el token con top-p:

| Secuencias | Un paso | Tokens/s | Contra una | KV caches |
|---:|---:|---:|---:|---:|
| 1 | 4,64 ms | 215 | 1,0 | 201 MB |
| 4 | 8,64 ms | 463 | 2,1 | 806 MB |
| 16 | 28,1 ms | 570 | 2,6 | 3 224 MB |

Con ventana y con otros tamaños:

| Ventana | Prefill de 2 048, CPU | GPU | Un token más, CPU | GPU |
|---:|---:|---:|---:|---:|
| no | 5,97 s | 485 ms | 48,1 ms | 4,56 ms |
| 512 | 4,99 s | 372 ms | 39,4 ms | 2,89 ms |
| 128 | 4,46 s | 329 ms | 37,9 ms | 2,46 ms |

| `d_model` x capas | Parámetros | Prefill de 2 048, CPU | GPU | Contra la CPU | Un token más, CPU | GPU | Contra la CPU |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 x 6 | 20,5 M | 962 ms | 79,7 ms | 12,1 | 8,11 ms | 1,70 ms | 4,8 |
| 512 x 12 | 39,4 M | 1,94 s | 159 ms | 12,2 | 16,2 ms | 3,29 ms | 4,9 |
| 768 x 6 | 44,9 M | 1,78 s | 151 ms | 11,7 | 14,6 ms | 1,98 ms | 7,4 |
| 768 x 12 | 87,5 M | 3,56 s | 303 ms | 11,7 | 29,0 ms | 3,84 ms | 7,5 |
| 1 024 x 6 | 78,8 M | 3,01 s | 238 ms | 12,7 | 24,0 ms | 2,33 ms | 10,3 |
| 1 024 x 12 | 154 M | 5,97 s | 485 ms | 12,3 | 48,1 ms | 4,56 ms | 10,6 |

### Lo que salió mal

- **La tarjeta se calienta y baja su reloj.** Con 12 capas el prefill tardaba 2,6 veces lo que con 6, y debía ser el doble. No eran los pesos ni el
  tamaño: con un motor recién creado tardaba 470 ms, y después de 72 segundos de la primera versión, 608. La tarjeta había llegado a 90 °C y su
  reloj había bajado de 1 965 a 1 410 MHz. Tras un minuto de reposo volvió a 470. Las dos corridas completas coincidían, porque las dos se
  calentaban igual. Ahora el arnés espera a que baje de 65 °C antes de cada medición, y entre corridas que duran segundos.
- **Qué cambia en las entradas anteriores: casi nada.** Se repitieron en frío 220 casos de GPU de las entradas 14, 15 y 17. El cambio
  típico es de 0,3 % o menos. Lo único que se movió con claridad es la capa de 1 024 a 4 096 con 2 048 filas, la más pesada: `registers` baja
  de 9,84 a 8,28 ms. Son 2 076 GFLOP/s, el 13 % de lo nominal y no el 11, y 49 veces más rápido que la primera versión y no 40.
- **Calculé mal la primera versión.** Esperaba 5 s en el prefill de 2 048 tokens y fueron 12,4. Usé 14 ps por producto, que vale con matrices chicas; con
  estas son 40, como ya mostraba la entrada 14.

### Conclusión

| Qué | Esperaba | Medí |
|---|---|---|
| Prefill de 2 048 tokens | de 0,5 a 0,65 s | 485 ms |
| La primera versión | unos 5 s | 12,4 s |
| Contra la CPU con 16 hilos | de 9 a 13 veces; la CPU, unos 6 s | 12,3 veces; 5,97 s |
| Prefill de 512, 128 y 32 tokens | de 90 a 130, de 20 a 35 y de 15 a 30 ms | 95,4, 27,6 y 26,2 ms |
| Un token más, con el contexto lleno | de 2,5 a 3,5 ms | 4,56 ms |
| La CPU en ese paso | de 45 a 55 ms en un hilo; de 20 a 30 con varios | 59,6 ms; 48,1 ms |
| 16 secuencias | de 15 a 25 ms; de 2 a 3 veces los tokens de una | 28,1 ms; 2,6 veces |
| Los KV caches | 202 MB cada uno | 201 MB |
| La ventana de 128 en el prefill | 25 % menos | 32 % menos |
| La ventana de 128 en el decode | menos de 10 % | 46 % menos |
| El doble de `d_model`; el doble de capas | 4 veces; 2 veces | 3,0 y 2,0 |

- **Con un modelo grande optimizar deja de ser opcional.** La primera versión de GPU tarda el doble que la CPU con 16 hilos. La optimizada es 26 veces
  más rápida que ella, y 497 veces más que la CPU directa, que tarda cuatro minutos.
- **El decode pasa de lanzar kernels a leer memoria.** Con poco contexto son 2,38 ms, y solo leer los 618 MB de pesos cuesta 1,5. Con el contexto
  lleno se agregan 2,2 ms, que son de la atención: cada secuencia recorre 2 048 claves por cabeza y cada warp hace 256 de ellas en serie.
- **El lote rinde mucho menos que con el modelo chico,** 2,6 veces con 16 secuencias contra 14. Había escrito por qué: lo que se ahorraba eran lanzamientos.
- **La ventana sí importa aquí.** Con el modelo entrenado casi no se notaba. Con 2 048 posiciones ahorra un tercio del prefill y casi la mitad del decode.
- **En la CPU los hilos no ayudan al decode,** al revés de lo que esperaba. Con una sola fila el motor reparte la atención y no las capas lineales.
  Probé repartirlas también: con 4 hilos baja de 38 a 32 ms con poco contexto, y con 8 o 16 sube a 45.

### Siguiente

- Repartir las claves de una consulta entre más bloques, para el decode con contextos largos.
- Elegir entre `warp` y `registers` mirando también cuántas entradas tiene la capa: la regla salió de capas chicas.
- Comparar con PyTorch, que usa los mismos pesos.

## 23. Contra PyTorch

- **Fecha:** 2026-12-16
- **Benchmarks:** `scoreboard_bench`, `torch_scoreboard.sh` y `torch_kernels.py`
- **Máquina:** `rtx3060ti`
- **Datos:** [`scoreboard.csv`](../results/rtx3060ti/scoreboard.csv), [`torch_scoreboard.csv`](../results/rtx3060ti/torch_scoreboard.csv), [`torch_cpu.csv`](../results/rtx3060ti/torch_cpu.csv),
  [`torch_kernels.csv`](../results/rtx3060ti/torch_kernels.csv) y [`gpu_linear_cool.csv`](../results/rtx3060ti/gpu_linear_cool.csv), que es la capa lineal de la entrada 14 medida en frío
- **Figura:** [`scoreboard.png`](../results/rtx3060ti/scoreboard.png)

### Pregunta

Los siete escenarios del enunciado, con los mismos pesos, la misma precisión y la misma tarjeta. ¿Dónde gana el motor, dónde
gana PyTorch, y por qué?

### Qué esperaba

Los tiempos de PyTorch de los siete escenarios ya los había visto en una primera corrida, con la tarjeta posiblemente caliente, así que
aquí no cuentan como predicción. Escrito antes de repetirla en frío y antes de medir el servidor con esa carga y los kernels
sueltos de PyTorch:

- **En frío PyTorch mejora solo donde calienta la tarjeta:** el prefill de 2 048 tokens, de 140 a entre 110 y 130 ms. Los demás, igual.
- **El servidor (S7) con 16 clientes, prompts de 64 tokens y 64 tokens nuevos:** entre 11 000 y 13 500 tokens por segundo contra unos
  2 500, de 4 a 5 veces más.
- **La capa lineal grande, con 2 048 filas:** PyTorch llama a cuBLAS. Espero entre 2 y 4 ms contra los 8,3 nuestros. Es lo que explicaría
  el prefill, que es casi todo producto de matrices.
- **La misma capa con una sola fila:** al revés. Espero entre 50 y 80 µs contra 43, porque ahí cuenta lo que cuesta cada llamada.
- **Lo que cuesta una operación mínima en PyTorch:** entre 10 y 20 µs contra los 7 de lanzar un kernel desde C++. Con unas 25 por
  capa, explicaría por qué pierde el decode del modelo chico.
- **La atención completa:** PyTorch tiene un kernel propio que trabaja por bloques de consultas y claves, y reutiliza cada clave. El nuestro
  la lee una vez por cada grupo de 8 consultas. Con ventana PyTorch usa otro camino, con la máscara entera, y por eso pierde.

### Cómo se midió

Los dos con los mismos pesos, en FP32, sobre la misma tarjeta. `scoreboard_bench` mide los casos tal como los define `bench_torch.py`: los mismos
tamaños, con la elección del token incluida, y en el servidor 16 clientes con un prompt de 64 tokens que piden 64 más. Compara
además los logits con los de la CPU en la misma corrida; que son los de PyTorch lo comprueban `gpu_reference_test` y la entrada 22.

PyTorch es el 2.5.1 con CUDA 12.1, con el script del curso sin tocar. `torch_scoreboard.sh` lo corre escenario por escenario y deja enfriar la
tarjeta antes de cada uno, como hace el arnés con el motor. Medianas de 20 corridas; dos tandas completas, se versiona la segunda. El cambio típico entre
tandas es de 0,4 % en el motor y 1,9 % en PyTorch.

Una ventaja para PyTorch y una para el motor: en S5 el motor cuenta también subir los parámetros y bajar los tokens, y PyTorch los deja en la
tarjeta; en S6 `tokenizers` corre en la CPU, porque no tiene versión de GPU.

**Corrección del 2026-12-17:** en S6 el script le pasa el corpus a `tokenizers` como un solo texto, y así no puede usar los hilos. Con los cuentos por separado tarda 1,14 s y no 10,4. Lo cuenta la entrada 27.

### Resultado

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

![Cuántas veces más rápido es cada uno en los siete escenarios](../results/rtx3060ti/scoreboard.png)

`torch.compile` no pudo usar los grafos de CUDA con este modelo: avisa que tiene operaciones incompatibles y entradas que se modifican. Mejora
los pasos de decode de una secuencia, de 11,0 a 7,7 ms en el grande y a la mitad en el chico. Lo demás cambia poco o empeora.

Las capas lineales sueltas, que en PyTorch son una llamada a cuBLAS:

| Capa lineal | Filas | Motor | PyTorch | PyTorch / motor | Motor, GFLOP/s | PyTorch, GFLOP/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 a 1 024 | 1 | 7,57 µs | 40,3 µs | 5,3 | 69 | 13 |
| 256 a 1 024 | 256 | 85,3 µs | 30,3 µs | 0,36 | 1 573 | 4 427 |
| 1 024 a 256 | 1 | 7,41 µs | 38,8 µs | 5,2 | 71 | 14 |
| 1 024 a 256 | 256 | 187 µs | 30,9 µs | 0,17 | 717 | 4 340 |
| 1 024 a 4 096 | 1 | 42,8 µs | 43,2 µs | 1,0 | 196 | 194 |
| 1 024 a 4 096 | 2 048 | 8,28 ms | 1,93 ms | 0,23 | 2 076 | 8 923 |

Y en la CPU, contra PyTorch con 16 hilos:

|  | Nuestra mejor CPU | PyTorch en la CPU | PyTorch / motor |
| :--- | ---: | ---: | ---: |
| Un token más, modelo entrenado, contexto 256 | 1,92 ms | 6,12 ms | 3,2 |
| Un token más, modelo grande, contexto 2 048 | 48,1 ms | 57,2 ms | 1,2 |
| Primer token, modelo grande, 512 tokens | 1,18 s | 573 ms | 0,49 |
| Primer token, modelo grande, 2 048 tokens | 5,97 s | 2,20 s | 0,37 |
| Atención completa, 2 048 | 136 ms | 19,9 ms | 0,15 |
| Atención con ventana, 2 048 | 16,0 ms | 45,2 ms | 2,8 |
| Elegir 64 tokens con top-p | 1,47 ms | 1,99 ms | 1,4 |

### Por qué gana cada uno

- **El prefill del modelo grande lo gana PyTorch por el producto de matrices.** En una capa lineal de 1 024 a 4 096 con 2 048 filas, cuBLAS llega a
  8 923 GFLOP/s, el 55 % de lo nominal, y `registers` a 2 076, el 13 %. La cuenta cierra. Las capas lineales y la atención, sumadas, dan 298 y 165 ms de los
  480 del motor, y 69 y 63 de los 141 de PyTorch.
- **Qué tiene cuBLAS que a `registers` le falta.** Cada bloque nuestro cubre 64 × 64 salidas, así que usa 64 veces cada valor que trae de la memoria: son
  0,06 bytes por operación. Para los 8 923 GFLOP/s de cuBLAS harían falta 560 GB/s, más de lo que da la tarjeta. Solo se llega con cuadrados más grandes, que
  reutilicen más. Es una cuenta, no una prueba: no probé cuadrados más grandes.
- **La atención completa la gana PyTorch, por hasta 4,8 veces.** El nuestro lee cada clave y cada valor una vez por cada grupo de 8 consultas, y los
  recorre de a uno. No miré el kernel de PyTorch; que trabaje por cuadrados de consultas y claves es lo que supongo.
- **La atención con ventana la gana el motor, y más cuanto más largo el texto:** 3,4 veces con 2 048 posiciones. PyTorch no tiene una forma de decir «ventana»: recibe la
  máscara entera y tarda el doble que sin ella. El motor solo recorre la banda.
- **El modelo de referencia usa ese camino lento.** Pasa siempre una máscara, aunque la atención sea completa. Con `is_causal=True` el prefill de
  PyTorch bajaría a unos 112 ms, y su ventaja sería mayor.
- **Los pasos de decode los gana el motor porque lanza menos y más barato.** Sumar dos números en PyTorch cuesta 13,8 µs, y lanzar un kernel desde C++, 7. Con
  el modelo chico, donde casi todo es lanzar, la diferencia es de 8,9 veces, y de 4,3 contra la versión compilada. Con el grande y 16 secuencias ya pesa el cálculo, y
  queda en 1,3.
  **Corrección del 2026-12-17:** ese 1,3 vale con el contexto lleno. Con poco contexto y 16 secuencias gana PyTorch por el doble; lo cuenta la entrada 24.
- **Elegir el token** son unas nueve operaciones en PyTorch y un solo kernel aquí.
- **El servidor entrega 5,2 veces más tokens por segundo** que el lazo de PyTorch, por lo mismo que el decode. Y eso que PyTorch hace juntos los 16 prefill y el
  servidor los hace de a uno.
- **En la CPU la historia se repite.** PyTorch gana por 2,7 veces en el prefill grande y pierde en el paso del modelo chico. Lo atribuyo, sin
  comprobarlo, a que su biblioteca usa las instrucciones de a 8 valores: el motor se compila sin `-march=native` y usa las de a 4.

### Lo que salió mal

- **Una prueba falló una vez y no sé cuál.** Fue al verificar este cambio en la PC, con la emulación, y el script de verificación no guardó la
  salida. Las 55 pruebas se repitieron después siete veces sin ninguna falla. Se suma a lo que cuenta la entrada 16 sobre esa máquina.
  Ahora el script guarda la salida completa cuando algo falla.

### Conclusión

| Qué | Esperaba | Medí |
|---|---|---|
| El prefill de 2 048 de PyTorch, en frío | de 110 a 130 ms | 141 ms, igual que en la primera corrida: sus corridas son cortas y no llegan a calentarla |
| El servidor, S7 | de 11 000 a 13 500 tokens/s, de 4 a 5 veces | 13 039, 5,2 veces |
| La capa grande de PyTorch con 2 048 filas | de 2 a 4 ms | 1,93 ms |
| La misma con una fila | de 50 a 80 µs, contra 43 | 43,2 µs: empatan |
| Una operación mínima de PyTorch | de 10 a 20 µs | 13,8 µs |

**El motor gana donde hay poco trabajo por operación, y PyTorch donde hay mucho.** Son los dos extremos que muestra todo el proyecto: de un lado manda lo que
cuesta lanzar, del otro lo bien que se reutiliza cada lectura.

### Siguiente

- Cuadrados más grandes en la capa lineal y en la atención, que es donde está toda la diferencia.
- Las líneas de tiempo de los dos lados con `nsys`.

## 24. Qué hace la tarjeta mientras el motor responde

- **Fecha:** 2026-12-17
- **Benchmarks:** `timeline_bench` y `torch_timeline.py`, con Nsight Systems
- **Máquina:** `rtx3060ti`
- **Datos:** [`timeline.csv`](../results/rtx3060ti/timeline.csv) y [`timeline_events.csv`](../results/rtx3060ti/timeline_events.csv)
- **Figuras:** [`timeline_run.png`](../results/rtx3060ti/timeline_run.png) y [`timeline_step.png`](../results/rtx3060ti/timeline_step.png)

### Pregunta

En una petición sola y en un lote de 16, ¿qué parte del tiempo la tarjeta calcula, qué parte copia y qué parte espera? ¿Y qué se ve al
poner al lado un paso de PyTorch, que es lo que explicaría la entrada 23?

### Qué esperaba

Escrito antes de perfilar:

- **Una petición sola con el modelo entrenado:** un paso de decode lanza 64 kernels y tarda unos 700 µs. Con 7 µs por lanzamiento, calculo que la
  tarjeta trabaja entre el 30 y el 50 % del paso y el resto espera el próximo kernel. Las copias, menos del 1 %.
- **El lote de 16 con el mismo modelo:** los mismos 64 kernels, pero más largos. Entre el 60 y el 75 %.
- **El modelo grande:** más del 90 % con una secuencia y más del 97 % con 16. Ahí manda el cálculo.
- **PyTorch con el modelo entrenado:** de 400 a 500 kernels por paso, y la tarjeta ocupada entre el 5 y el 15 %. Compilado, menos kernels y entre
  el 15 y el 25 %. Con el grande y 16 secuencias, más del 85 %: por eso ahí casi empata.
- **Los 16 prefill del lote,** que el servidor hace de a uno: entre el 15 y el 20 % del tiempo de esa corrida.
- **Lo que cuesta mirar:** `nsys` anota cada lanzamiento. Espero entre 10 y 30 % más en el modelo chico y casi nada en el grande.

### Cómo se midió

El motor abre rangos de NVTX con los nombres del enunciado: `tokenize`, `prefill`, `decode` y `sample`. `timeline_bench` atiende con el servidor una petición
sola y 16 a la vez, con un prompt de 64 tokens y 64 más. `torch_timeline.py` hace lo mismo con el modelo del curso, y al final de cada paso lee el token, que es lo que
necesita un servidor para entregarlo.

`bench/timeline.sh` corre cada programa dos veces, sin perfilar y con `nsys`, y `bench/nsys_summary.py` saca las cuentas de la captura. Cada kernel se asigna al rango que lo
lanzó. Medianas de 20 corridas sin perfilar y de 5 con `nsys`, que son más de 300 pasos de decode. Dos tandas completas, se versiona la segunda; el cambio típico
entre tandas es de 0,4 %.

Nsight Compute (`ncu`) no funciona en esta máquina: avisa que no puede perfilar una tarjeta a través de WSL. El enunciado permite en ese caso calcular el ancho de banda y
los FLOP/s con conteos propios, y así se hará el roofline.

### Resultado

| Modelo | Secuencias | Quién | Sin perfilar | Kernels por paso | Calcula | Copia | Espera | Lo que agrega nsys |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Entrenado | 1 | Este motor | 46,5 ms | 64 | 38 % | 0,22 % | 62 % | 9,6 % |
| Entrenado | 1 | PyTorch | 415 ms | 225 | 7,6 % | 0,14 % | 92 % | 39 % |
| Entrenado | 1 | PyTorch, compilado | 203 ms | 110 | 11 % | 0,15 % | 89 % | 32 % |
| Entrenado | 16 | Este motor | 78,1 ms | 64 | 62 % | 0,16 % | 38 % | 7,2 % |
| Entrenado | 16 | PyTorch | 408 ms | 208 | 14 % | 0,17 % | 86 % | 39 % |
| Entrenado | 16 | PyTorch, compilado | 207 ms | 112 | 17 % | 0,089 % | 83 % | 30 % |
| Grande | 1 | Este motor | 179 ms | 124 | 88 % | 0,063 % | 12 % | 2,0 % |
| Grande | 1 | PyTorch | 755 ms | 375 | 17 % | 0,12 % | 81 % | 48 % |
| Grande | 1 | PyTorch, compilado | 348 ms | 176 | 31 % | 0,094 % | 68 % | 34 % |
| Grande | 16 | Este motor | 1,58 s | 124 | 98 % | 0,0087 % | 1,9 % | 0,80 % |
| Grande | 16 | PyTorch | 801 ms | 389 | 30 % | 0,12 % | 70 % | 39 % |
| Grande | 16 | PyTorch, compilado | 409 ms | 215 | 59 % | 0,046 % | 41 % | 31 % |

![El servidor con una petición y con 16, del submit al último token](../results/rtx3060ti/timeline_run.png)

![Un paso de decode del motor y de PyTorch, kernel por kernel](../results/rtx3060ti/timeline_step.png)

- **Con una sola petición, el 94 % del tiempo es decode** y la tarjeta espera el 62 %. Entre un kernel y el siguiente pasan 7,5 µs, que es lo que cuesta lanzar, y un kernel dura
  4,5. El LayerNorm de una sola fila se lleva casi tanto como todas las capas lineales, 78 contra 90 µs.
- **Las copias no pesan.** Lo único que viaja en cada paso son los tokens: el 0,2 % del tiempo.
- **Con 16 peticiones** el paso tarda 915 µs en vez de 766 y entrega 16 tokens. Los 16 prefill, de a uno, son el 27 % del tiempo.
- **PyTorch lanza 3,5 veces más kernels** para el mismo paso, y entre uno y otro la tarjeta espera más del triple. Con el modelo entrenado calcula el 8 % del tiempo. `torch.compile` los baja a la
  mitad porque junta operaciones, y por eso tarda la mitad.

**Y apareció una derrota que la entrada 23 no mostraba.** Con el modelo grande, 16 secuencias y poco contexto, el motor tarda 1,58 s y PyTorch 801 ms; compilado, 409. La
tarjeta trabaja el 98 % del tiempo, pero trabaja mal: las capas lineales de un paso son 18,3 ms en el motor y 2,2 en PyTorch. En la entrada 23 el motor ganaba este caso
por 1,3 porque ahí el contexto está lleno, y la atención con máscara de PyTorch tarda tanto que tapa la diferencia.

La causa está en los kernels que tiene el motor. Con una fila usa uno que lee la matriz una vez. Con muchas, uno que hace cuadrados de 64 × 64 y cuesta lo mismo con 16 filas que con
64. Para 16 filas no hay uno bueno: en la capa de 1 024 a 4 096 el mejor tarda 327 µs, cuBLAS 64, y leer la matriz una vez serían 41.

### Lo que salió mal

- **`nsys` no grababa ningún kernel.** Terminaba bien y avisaba que la captura no tenía datos de CUDA; los rangos y las llamadas sí estaban. Lo reduje a un programa de 50
  kernels y probé cinco combinaciones de opciones, sin cambios. Entonces usé directamente CUPTI, la biblioteca sobre la que trabaja `nsys`, y vio los 20 de 20 de otra prueba. O sea que los datos llegaban y
  `nsys` los tiraba. NVIDIA lo documenta: en WSL2 no logra pasar las marcas de tiempo de la tarjeta al reloj de la CPU, y se arregla con `CuptiUseRawGpuTimestamps=false` en su archivo de configuración, a
  cambio de algo de precisión. Con eso grabó 200 de 200. `timeline.sh` lo pone solo cuando detecta WSL.
- **Los kernels de PyTorch cambiaban de una tanda a otra,** 59 contra 82 ms en el mismo caso. No era ruido: todos los kernels se estiraban juntos, hasta 2,6 veces. Con la tarjeta parada más del 80 % del
  tiempo, el controlador le baja el reloj, como en la entrada 11. El reloj no lo medí aquí: es el mismo síntoma. Si es eso, esperar cuesta dos veces: no se calcula, y después se
  calcula más lento.
- **La primera figura mentía.** De los 225 kernels de PyTorch se veían unos 40, porque los que duran menos que un píxel desaparecían. Ahora lo tiñen en proporción a lo que duran.

### Conclusión

| Qué | Esperaba | Medí |
|---|---|---|
| Cuánto calcula la tarjeta con una petición, modelo entrenado | del 30 al 50 % | 38 % |
| Lo mismo con 16 | del 60 al 75 % | 62 % |
| El modelo grande, con 1 y con 16 | más del 90 y del 97 % | 88 y 98 % |
| PyTorch con el modelo entrenado | de 400 a 500 kernels, del 5 al 15 % | 225 kernels, 8 % |
| PyTorch compilado | del 15 al 25 % | 11 % |
| PyTorch con el grande y 16 secuencias | más del 85 % | **30 %**: con poco contexto le sobra tarjeta y aun así gana |
| Los 16 prefill | del 15 al 20 % del tiempo | 27 % |
| Lo que agrega `nsys` | de 10 a 30 % en el modelo chico | de 7 a 10 % en el motor; en PyTorch, de 30 a 48 %, que no lo había previsto |

**Que la tarjeta esté ocupada no quiere decir que rinda.** El motor la tiene al 98 % y pierde; PyTorch, al 30 % y gana. La línea de tiempo dice cuándo trabaja, y para saber si lo hace
bien hace falta comparar lo que calcula con lo que podría: eso es el roofline.

### Siguiente

- El roofline, con conteos propios.
- Un kernel para pocas filas, que lea la matriz una vez y la use para todas.

## 25. El roofline

- **Fecha:** 2026-12-17
- **Benchmark:** `roofline_bench`, con Nsight Systems
- **Máquina:** `rtx3060ti`
- **Datos:** [`roofline.csv`](../results/rtx3060ti/roofline.csv)
- **Figuras:** [`roofline.png`](../results/rtx3060ti/roofline.png) y [`roofline_linear.png`](../results/rtx3060ti/roofline_linear.png)

### Pregunta

¿Qué frena a cada kernel, leer la memoria o calcular, y qué tan cerca está de lo mejor que permite la tarjeta?

### Qué esperaba

Escrito antes de medir. Las cuentas parten de tiempos de entradas anteriores:

- **Los techos:** entre 400 y 430 GB/s de lectura, contra 448 nominales. Para calcular, entre 17 000 y 19 000 GFLOP/s: más que los 16 200 nominales, porque la
  tarjeta sube el reloj por encima del anunciado.
- **Las capas lineales con una fila** hacen media operación por byte, así que las frena la memoria. Con el modelo grande, entre el 85 y el 95 % del techo: es leer la matriz y casi nada
  más. Con el entrenado, entre el 45 y el 60 %, porque sus matrices son chicas para ocupar la tarjeta.
- **Con 16 filas:** unas 8 operaciones por byte, y el techo sube 16 veces. El modelo grande, por debajo del 10 %. Es la derrota de la entrada 24.
- **Las capas lineales del prefill:** las frena el cálculo, y llegan a entre el 10 y el 13 % en el modelo grande.
- **La atención del decode:** media operación por byte, y agrupar secuencias no la mueve, porque cada una lee sus propias claves. Entre el 20 y el 35 % del techo.
- **El LayerNorm y la convolución:** una operación por byte o menos. En el prefill grande, entre el 50 y el 80 %; con una fila, menos del 5 %.

### Cómo se midió

`roofline_bench` mide los dos techos: un kernel que solo suma un arreglo de 256 MB y otro que solo hace multiplicaciones con suma. Después hace pasadas enteras del
motor, un prefill y pasos de decode con 1 y con 16 secuencias, con el contexto lleno. El tiempo de cada kernel es el que grabó `nsys` en la tarjeta, sin lo que cuesta lanzarlo.

Las operaciones y los bytes los cuenta [`bench/roofline.py`](../bench/roofline.py), porque `ncu` no funciona en esta máquina (entrada 24). Cuenta sumas y productos, y los bytes que la operación no
puede evitar: leer una vez cada dato y escribir una vez cada resultado. Con esa cuenta el lugar en el eje horizontal es de la operación y no de cómo se programó, y la distancia al
techo es todo lo que se podría ganar. No cuenta la GELU ni la exponencial.

Medianas de 5 corridas. Dos tandas completas, se versiona la segunda; el cambio típico es de 0,3 %.

### Resultado

La tarjeta lee 422 GB/s y hace 17 608 GFLOP/s. El cambio de un techo a otro está en 42 operaciones por byte.

| Modelo | Fase | Operación | Operaciones por byte | GFLOP/s | Techo | Alcanza | El techo lo pone |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Entrenado | Decode, 1 | Capas lineales | 0,50 | 102 | 210 | 49 % | la memoria |
| Entrenado | Decode, 1 | Atención | 0,50 | 9,42 | 210 | 4,5 % | la memoria |
| Entrenado | Decode, 1 | LayerNorm | 0,50 | 0,442 | 211 | 0,21 % | la memoria |
| Entrenado | Decode, 1 | Convolución | 0,28 | 0,767 | 119 | 0,65 % | la memoria |
| Entrenado | Decode, 16 | Capas lineales | 7,3 | 506 | 3 091 | 16 % | la memoria |
| Entrenado | Decode, 16 | Atención | 0,50 | 147 | 210 | 70 % | la memoria |
| Entrenado | Decode, 16 | LayerNorm | 0,94 | 7,62 | 397 | 1,9 % | la memoria |
| Entrenado | Decode, 16 | Convolución | 0,68 | 13,5 | 287 | 4,7 % | la memoria |
| Entrenado | Prefill | Capas lineales | 50 | 959 | 17 608 | 5,4 % | el cálculo |
| Entrenado | Prefill | Atención | 32 | 619 | 13 566 | 4,6 % | la memoria |
| Entrenado | Prefill | LayerNorm | 1,0 | 115 | 421 | 27 % | la memoria |
| Entrenado | Prefill | Convolución | 0,75 | 171 | 315 | 54 % | la memoria |
| Grande | Decode, 1 | Capas lineales | 0,50 | 196 | 211 | 93 % | la memoria |
| Grande | Decode, 1 | Atención | 0,50 | 40,2 | 211 | 19 % | la memoria |
| Grande | Decode, 1 | LayerNorm | 0,50 | 0,626 | 211 | 0,30 % | la memoria |
| Grande | Decode, 1 | Convolución | 0,28 | 3,03 | 119 | 2,6 % | la memoria |
| Grande | Decode, 16 | Capas lineales | 7,8 | 267 | 3 301 | 8,1 % | la memoria |
| Grande | Decode, 16 | Atención | 0,50 | 178 | 211 | 84 % | la memoria |
| Grande | Decode, 16 | LayerNorm | 0,94 | 10,5 | 397 | 2,6 % | la memoria |
| Grande | Decode, 16 | Convolución | 0,68 | 48,5 | 287 | 17 % | la memoria |
| Grande | Prefill | Capas lineales | 256 | 1 978 | 17 608 | 11 % | el cálculo |
| Grande | Prefill | Atención | 256 | 634 | 17 608 | 3,6 % | el cálculo |
| Grande | Prefill | LayerNorm | 1,0 | 220 | 422 | 52 % | la memoria |
| Grande | Prefill | Convolución | 0,75 | 285 | 316 | 90 % | la memoria |

![Cada operación del motor en el roofline](../results/rtx3060ti/roofline.png)

- **Las capas lineales del decode grande llegan al 93 % del techo.** Con una secuencia no queda casi nada que ganar ahí: leer los pesos lleva ese tiempo. Solo se puede ir más rápido haciendo
  más con cada lectura, que es agrupar.
- **Agrupar mueve a las capas lineales y no mueve a la atención.** Con 16 secuencias las lineales pasan de 0,5 a 7,8 operaciones por byte, y su techo sube 16 veces. La atención se
  queda en 0,5, porque cada secuencia lee sus propias claves y valores.
- **Pero a la atención igual le sirve:** pasa del 19 al 84 % del mismo techo. Una sola consulta no alcanza a ocupar la tarjeta, y 16 sí.
- **Los dos puntos flojos** son las capas lineales con 16 filas, al 8 %, y todo el prefill, entre el 4 y el 11 %.
- **LayerNorm y convolución con pocas filas no los frena ni la memoria ni el cálculo.** Con una fila no pasan del 3 % porque son tan chicos que el kernel termina antes de que la tarjeta se llene. Importa
  cuántos se lanzan y no qué tan rápido calculan.

La capa lineal grande, según cuántas filas se calculan juntas, contra la de PyTorch:

![La capa lineal de 1 024 a 4 096 según las filas, en el motor y en PyTorch](../results/rtx3060ti/roofline_linear.png)

Con una fila los dos están contra el techo. Con 16, PyTorch sigue cerca, al 64 %, y el motor se queda en el 14. Con 2 048 están al 51 y al 12 %.

**Por qué el prefill queda tan abajo.** La cuenta supone que cada dato se lee una vez, y los kernels del motor leen más. El de la capa lineal vuelve a leer los pesos en cada cuadrado de 64 × 64: hace 16
operaciones por byte, y con eso su techo sería de 6 750 GFLOP/s. El de la atención lee cada clave una vez por cada 8 consultas: 4 por byte, 1 690. Llegan al 29 y al 38 % de esos techos, así que
tampoco es solo la memoria. Cuadrados más grandes subirían el techo, pero no alcanza con eso.

### Lo que salió mal

- **El primer techo de cálculo estaba mal.** Dio 15 334 GFLOP/s, menos que los 16 200 nominales, con la tarjeta por encima del reloj nominal. Mi kernel gastaba una parte de las instrucciones en contar las vueltas del
  lazo. Con 16 pasos por vuelta dio 17 608, el 93 % de lo que daría la tarjeta a 1 950 MHz sin perder ni un ciclo. Con el techo viejo, todos los porcentajes del prefill habrían salido mejores de lo que son.
- **El punto más importante de la figura quedaba tapado.** Las capas lineales del decode caen casi encima de la atención de 16 secuencias. Ahora se dibujan al final.

### Conclusión

| Qué | Esperaba | Medí |
|---|---|---|
| Lectura | de 400 a 430 GB/s | 422 |
| Cálculo | de 17 000 a 19 000 GFLOP/s | 17 608 |
| Capas lineales con una fila, modelo grande | del 85 al 95 % | 93 % |
| Lo mismo, modelo entrenado | del 45 al 60 % | 49 % |
| Con 16 filas, modelo grande | menos del 10 % | 8,1 % |
| Capas lineales del prefill grande | del 10 al 13 % | 11 % |
| La atención del decode | del 20 al 35 %, sin que agrupar cambie nada | 19 % con una secuencia y **84 % con 16** |
| LayerNorm y convolución en el prefill grande | del 50 al 80 % | 52 y 90 % |
| Lo mismo con una fila | menos del 5 % | 0,3 y 2,6 % |

**En el decode de una secuencia el motor ya hace lo que la memoria permite. En el de 16 y en el prefill, no,** y ahí es donde PyTorch le gana.

### Siguiente

- Un kernel para pocas filas: es el punto con más distancia al techo en el caso que más usa el servidor.
- Cuadrados más grandes para el prefill.

## 26. Desde qué tamaño conviene cada kernel, contando las copias

- **Fecha:** 2026-12-17
- **Benchmark:** `gpu_crossover_bench`
- **Máquina:** `rtx3060ti`
- **Datos:** [`gpu_crossover.csv`](../results/rtx3060ti/gpu_crossover.csv)
- **Figuras:** [`gpu_crossover.png`](../results/rtx3060ti/gpu_crossover.png) y [`gpu_crossover_big.png`](../results/rtx3060ti/gpu_crossover_big.png)

### Pregunta

La entrada 11 midió desde cuántas filas le gana a la CPU cada kernel en su primera versión. Con los kernels que el motor usa hoy, ¿desde cuántas, solos y contando lo que
cuesta subir sus datos y bajar el resultado?

### Qué esperaba

Escrito antes de medir. Las copias cuestan unos 30 µs cada una más 0,11 µs por KB (entrada 1), y el kernel más chico, 7:

- **Las capas lineales solas:** ganan desde la primera fila, salvo `proj` en el modelo entrenado, que la CPU hace en 6,4 µs: desde 2.
- **Las capas lineales con copias, modelo entrenado:** unos 65 µs como mínimo, y 95 las que suman a lo que había, porque suben dos arreglos. Desde 2 o 4 filas en `qkv` y `fc1`; desde
  4 en `fc2`; entre 16 y 32 en `proj`.
- **Con copias, modelo grande:** desde la primera fila, menos `proj`.
- **El LayerNorm:** solo, desde 16 o 32 filas. Con copias, nunca: cada fila cuesta más copiarla que calcularla en la CPU.
- **La convolución y los embeddings con copias:** nunca, por lo mismo.
- **La atención:** sola, desde entre 4 y 16 posiciones; con copias, entre 16 y 64 en el modelo entrenado.
- **Con 256 filas y copias,** `fc1` del modelo entrenado entre 3 y 5 veces más rápida que la CPU con hilos, contra 1,3 sin optimizar.

### Cómo se midió

Cada operación como la lanza el motor: las capas lineales ya incluyen la GELU o la suma que les sigue, y la atención, guardar las claves y los valores. Con copias quiere
decir subir todo lo que recibe, también lo que ya había en la salida si le suma, y bajar el resultado. Los pesos están siempre en la tarjeta.

La mejor CPU es la más rápida entre un hilo, 8 y 16, medidos en la misma corrida. Los valores son al azar, con las formas del modelo entrenado y del grande, y el resultado de la GPU se compara con el de
la CPU en cada caso. Medianas de 20 corridas. Dos tandas completas, se versiona la segunda; el cambio típico es de 0,8 %.

### Resultado

«Desde» es la menor cantidad de filas con que gana en esa y en todas las que siguen.

| Modelo | Operación | Gana desde, sola | Gana desde, con copias | Veces con 256 filas, sola | Con copias |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Entrenado | Lineal de consultas, claves y valores | 1 | 8 | 8,8 | 2,6 |
| Entrenado | Lineal de salida de la atención | 2 | 256 | 7,5 | 1,6 |
| Entrenado | Lineal que abre el MLP, con GELU | 1 | 8 | 19 | 5,0 |
| Entrenado | Lineal que cierra el MLP | 1 | 8 | 4,9 | 2,1 |
| Entrenado | Lineal de los logits | 1 | 8 | 11 | 2,9 |
| Entrenado | Atención | 16 | 64 | 13 | 3,4 |
| Entrenado | LayerNorm | 32 | nunca | 15 | 0,80 |
| Entrenado | Convolución | 32 | nunca | 9,7 | 0,35 |
| Entrenado | Embeddings | 256 | nunca | 1,3 | 0,12 |
| Grande | Lineal de consultas, claves y valores | 1 | 1 | 10 | 6,7 |
| Grande | Lineal de salida de la atención | 1 | 2 | 12 | 5,2 |
| Grande | Lineal que abre el MLP, con GELU | 1 | 1 | 13 | 8,1 |
| Grande | Lineal que cierra el MLP | 1 | 1 | 11 | 7,6 |
| Grande | Lineal de los logits | 1 | 1 | 12 | 6,1 |
| Grande | Atención | 8 | 32 | 10 | 3,6 |
| Grande | LayerNorm | 8 | nunca | 20 | 0,69 |
| Grande | Convolución | 8 | nunca | 27 | 0,41 |
| Grande | Embeddings | 64 | nunca | 4,3 | 0,19 |

![Las curvas de cruce de cada operación con el modelo entrenado](../results/rtx3060ti/gpu_crossover.png)

![Las curvas de cruce de cada operación con el modelo grande](../results/rtx3060ti/gpu_crossover_big.png)

- **Una ida y vuelta cuesta 62 µs aunque no se mueva casi nada,** y el kernel más chico 7,4. Con copias, ese es el piso contra el que compite la CPU.
- **El LayerNorm, la convolución y los embeddings no convienen nunca con copias.** Con 256 filas el LayerNorm tarda 7 µs en la tarjeta y 137 con sus copias; la CPU, 109. Hacen tan
  pocas cuentas por valor que copiarlo cuesta más que calcularlo.
- **Las capas lineales del modelo grande convienen desde la primera fila, aun con copias.** Una fila de la que abre el MLP son 4 millones de productos: 811 µs en la CPU y 128 con copias.
- **Por eso el motor deja todo en la tarjeta.** Sueltas y con copias, cuatro de las nueve operaciones del modelo entrenado recién convienen desde 8 filas, dos necesitan más y tres no convienen nunca. Dentro del motor viajan solo los tokens, que son
  el 0,2 % del tiempo (entrada 24).

La salida de la atención es un caso de empate: con el modelo entrenado y copias gana con 32 y con 64 filas, pierde por 1 % con 128 y vuelve a ganar con 256.

### Lo que salió mal

- **Con 8 hilos la CPU dio dos tiempos distintos** en las capas lineales grandes: con 128 filas, 1,7 ms en una tanda y 3,5 en la otra. El procesador tiene dos grupos de cuatro núcleos, cada uno con su
  caché, y supongo que depende de cómo caen los hilos; no lo comprobé. Cambia por cuánto gana la GPU en esos casos, entre 14 y 19 veces en la que abre el MLP, y no quién gana. La única que cambió de ganador es la
  convolución grande con 2 048 filas y copias, que queda en empate.

### Conclusión

| Qué | Esperaba | Medí |
|---|---|---|
| Capas lineales solas, modelo entrenado | desde 1 fila; `proj`, desde 2 | igual |
| `qkv`, `fc1` y `fc2` con copias | desde 2 o 4 filas | desde 8; con 2 y 4, `fc1` empata |
| `proj` con copias | desde 16 o 32 | desde 32, con un empate en 128 |
| Capas lineales del modelo grande con copias | desde 1; `proj`, después | desde 1; `proj`, desde 2 |
| LayerNorm | solo, desde 16 o 32; con copias, nunca | 32, y 8 en el grande; nunca |
| Convolución y embeddings con copias | nunca | nunca |
| Atención | sola, de 4 a 16; con copias, de 16 a 64 | 16 y 8; 64 y 32 |
| `fc1` con 256 filas y copias | de 3 a 5 veces | 3,8 y 5,0 en las dos tandas |

**La GPU conviene cuando se calcula mucho por cada valor que se mueve.** Es la misma cuenta del roofline, con el cable en lugar de la memoria de la tarjeta.

### Siguiente

- Codificar el corpus con `tokenizers`, que es otra comparación que falta.

## 27. El tokenizador contra `tokenizers` de Hugging Face

- **Fecha:** 2026-12-17
- **Benchmark:** `hf_tokenizers_bench.py`
- **Máquina:** `rtx3060ti`
- **Datos:** [`hf_tokenizers.csv`](../results/rtx3060ti/hf_tokenizers.csv)

### Pregunta

La entrada 23 comparó aprender 768 merges con la biblioteca `tokenizers`. ¿Y con 256 y 512? ¿Y codificar el corpus entero, si los dos tienen que dar los mismos tokens?

### Qué esperaba

Escrito antes de medir. La biblioteca está en Rust, corre en la CPU y reparte los cuentos entre hilos:

- **Aprender:** entre 8 y 11 s con cualquier cantidad de merges, porque lo que tarda es cortar el texto en palabras y contarlas. La GPU, de 12 a 25 veces más rápida.
- **Codificar con sus propios merges,** que es como se usa: entre 1 y 2 s con 16 hilos y entre 8 y 15 con uno. Más lenta que este tokenizador, que tarda 0,60 s con 16 hilos y 0,43 en la GPU.
- **Codificar con los merges de este proyecto:** más lento, entre 1,5 y 4 s con 16 hilos. Sin cortar en palabras, cada cuento es una sola palabra larga y no hay repetidas que aprovechar.
- **Los tokens:** con los mismos merges, idénticos a los 6 502 281 de este proyecto.

### Cómo se midió

`tokenizers` 0.23.3, sobre los 27 630 cuentos del corpus por separado, con un hilo y con 16. Aprende como se usa normalmente: primero corta el texto en palabras. Codifica de dos maneras: con los merges que
aprendió ella, y con los de este proyecto y sin cortar en palabras. En la segunda los tokens tienen que ser los mismos, y el programa se detiene si uno solo cambia.

Medianas de 10 corridas, que incluyen convertir el resultado a objetos de Python. Dos tandas, se versiona la segunda; ningún tiempo cambió más de 5 %. Los de este proyecto son los de las entradas 2, 20 y 21.

### Resultado

|  | 256 merges | 512 merges | 768 merges | Codificar el corpus |
| :--- | ---: | ---: | ---: | ---: |
| Este proyecto, un hilo | 8,71 s | 14,4 s | 20,5 s | 5,08 MB/s |
| Este proyecto, 16 hilos | 1,06 s | 2,43 s | 4,87 s | 37,3 MB/s |
| Este proyecto, GPU | 239 ms | 378 ms | 529 ms | 51,5 MB/s |
| `tokenizers`, un hilo | 4,71 s | 4,49 s | 4,46 s | 2,64 MB/s |
| `tokenizers`, 16 hilos | 828 ms | 976 ms | 1,14 s | 24,6 MB/s |
| `tokenizers` con nuestros merges, un hilo | — | — | — | 5,93 MB/s |
| `tokenizers` con nuestros merges, 16 hilos | — | — | — | 45,5 MB/s |

- **Con los mismos merges salen los mismos 6 502 281 tokens.** Es otra comprobación del tokenizador, contra un programa escrito por otros.
- **Al codificar, la biblioteca le gana a la CPU de este proyecto** por 17 % en un hilo y por 22 % con 16. La GPU le gana a ella por 13 %.
- **Al aprender, la GPU gana por 2,2 veces con 768 merges y por 3,5 con 256.** Con más merges la ventaja baja, porque a la biblioteca casi no le cuestan.

**Por qué aprende tan rápido en una CPU.** El corpus tiene 5,4 millones de palabras, pero solo 13 127 distintas, que juntas son 91 KB. La biblioteca las cuenta una vez y después aplica cada merge a esas 91 KB. Este proyecto
reescribe el texto entero, que son 22 MB al empezar. No es la misma cuenta: cortando en palabras ningún merge puede cruzar un espacio, y aquí varios lo hacen, como `", and the "`. Por eso los merges de este proyecto comprimen
más, 3,40 bytes por token contra 3,18.

### Lo que salió mal

- **La ventaja de 20 veces de la entrada 23 no es justa.** Ahí la biblioteca tardaba 10,4 s porque el script del curso le pasa el corpus como un solo texto de 22 MB, y así no puede repartirlo entre hilos. Con los cuentos
  por separado tarda 1,14. La medición estaba bien hecha y la tabla la conserva, porque es el escenario que define el enunciado; pero usada como corresponde la diferencia es de 2,2 veces.

### Conclusión

| Qué | Esperaba | Medí |
|---|---|---|
| Aprender con la biblioteca | de 8 a 11 s con cualquier cantidad | 4,5 s con un hilo y **1,1 con 16**; casi no depende de la cantidad |
| Cuánto gana la GPU al aprender | de 12 a 25 veces | de 2,2 a 3,5 |
| Codificar con sus merges | de 1 a 2 s con 16 hilos, de 8 a 15 con uno | 0,90 y 8,4 s |
| Codificar con los nuestros | de 1,5 a 4 s con 16 hilos, más lento que con los suyos | 0,49 s: casi el doble de **rápido** |
| Los tokens | idénticos | idénticos |

**Elegir mejor qué calcular valió más que calcularlo en una tarjeta.** Con 240 veces menos texto, 16 hilos quedan a 2,2 veces de la GPU.

### Siguiente

- Guardar lo que espera cada petición del servidor, para ver cómo se reparte.

## 28. Cómo se reparte la espera en el servidor

- **Fecha:** 2026-12-17
- **Benchmark:** `server_bench --latencies`
- **Máquina:** `rtx3060ti`
- **Datos:** [`server_latency.csv`](../results/rtx3060ti/server_latency.csv)
- **Figura:** [`server_latency.png`](../results/rtx3060ti/server_latency.png)

### Pregunta

La entrada 19 midió la mitad y el 95 % de las peticiones. ¿Cómo se reparten todas, y de qué depende que una tarde más que otra?

### Qué esperaba

Escrito antes de guardar las peticiones una por una, con las medianas de la entrada 19 a la vista:

- **La respuesta completa:** repartida casi pareja entre la más corta y la más larga, sin una cola de casos raros, porque cada petición pide entre 16 y 112 tokens al azar. El largo
  pedido explica más del 90 % de la diferencia con 1, 4 y 16 clientes.
- **Con 64 clientes explica menos,** entre el 70 y el 90 %, porque cada petición también espera los prefill de las que entran mientras ella genera.
- **El primer token con un cliente:** casi siempre igual, entre 1 y 2 ms. Con 64, mucho más disperso: de 1 a 30 ms, según cuántas entraron en la misma vuelta.
- **La peor de todas:** menos del doble que la del 95 %.

### Cómo se midió

La misma carga de la entrada 19: cada cliente manda una petición, espera la respuesta y manda otra, con un lugar del lote para cada uno. `--latencies` guarda una fila por petición de la última de las 20
corridas. Dos tandas completas, se versiona la segunda. Entre una y otra los percentiles cambiaron un 0,6 %, y contra la entrada 19, un 3 %; la tabla de aquella entrada no cambia.

### Resultado

| Clientes | Peticiones | Primer token, mitad | 95 % | La peor | Respuesta, mitad | 95 % | La peor | Lo que explica el largo |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 0,88 ms | 1,13 ms | 1,39 ms | 37,9 ms | 74,3 ms | 78,0 ms | 99 % |
| 4 | 256 | 1,54 ms | 2,32 ms | 3,92 ms | 45,5 ms | 80,7 ms | 90,2 ms | 99 % |
| 16 | 512 | 1,91 ms | 3,48 ms | 13,6 ms | 66,6 ms | 124 ms | 139 ms | 98 % |
| 64 | 1 024 | 3,64 ms | 6,04 ms | 49,7 ms | 151 ms | 293 ms | 362 ms | 94 % |

El primer token no cuenta la primera petición de cada cliente, que llegan todas juntas al empezar. La respuesta completa cuenta solo las que generaron algo.

![Qué parte de las peticiones ya recibió su respuesta, según cuántos clientes hay](../results/rtx3060ti/server_latency.png)

- **El largo pedido explica casi todo.** Con 64 clientes, el 94 % de la diferencia entre una respuesta y otra es cuántos tokens generó cada una. No hay peticiones con mala suerte: la peor tarda 1,2 veces lo que
  la del 95 %.
- **El primer token llega en escalones de unos 0,8 ms.** Es lo que tarda un prefill, y se hacen de a uno: la segunda que entra en una vuelta espera el de la primera, la tercera dos, y así.
- **La cola larga del primer token es el arranque.** Los 64 clientes mandan su primera petición a la vez y la última espera 64 prefill, unos 50 ms. Después, el 95 % lo recibe en 6 ms.
- **El 14 % de las peticiones no genera nada.** Son siempre las mismas: las del único prompt que termina en punto.

**Por qué un punto deja mudo al modelo.** En el corpus al punto casi siempre le sigue un espacio, y el tokenizador los junta en un solo token. El punto suelto aparece 27 017 veces, y al 95,8 % de ellas les sigue el fin del
texto. El modelo aprendió justo eso: un punto sin espacio es el final del cuento. Pasa igual en la CPU y en la GPU, con cualquier semilla. No es un error del servidor, pero quien escriba un prompt que termine en punto
recibe una respuesta vacía.

### Lo que salió mal

- **Las medianas de la entrada 19 incluyen las respuestas vacías.** Terminan en uno o dos milisegundos y bajan la mitad de la respuesta completa: con 64 clientes, de 151 a 129 ms. Los tokens por segundo no cambian, porque
  no suman ninguno. Los percentiles no lo mostraban; la curva entera, sí.

### Conclusión

| Qué | Esperaba | Medí |
|---|---|---|
| Lo que explica el largo, hasta 16 clientes | más del 90 % | de 98 a 99 % |
| Lo mismo con 64 | del 70 al 90 % | 94 %: esperar los prefill ajenos pesa parecido para todas |
| El primer token con un cliente | de 1 a 2 ms | 0,88 ms, y 1,39 la peor |
| El primer token con 64 | de 1 a 30 ms | 3,6 ms la mitad y 49,7 la peor, en el arranque |
| La peor respuesta | menos del doble que la del 95 % | 1,24 veces |

**El servidor es parejo: se espera según lo que se pide.** Lo que se podría mejorar es el primer token cuando entran muchas juntas, haciendo sus prefill en un solo paso.

### Siguiente

- Que el prompt de la demo no termine en punto.
- Juntar los prefill de las que entran en la misma vuelta.

## 29. Los escenarios en la CPU

- **Fecha:** 2026-12-18
- **Benchmark:** `scoreboard_bench --side cpu`
- **Máquina:** `rtx3060ti`
- **Datos:** [`scoreboard_cpu.csv`](../results/rtx3060ti/scoreboard_cpu.csv)

### Pregunta

La tabla principal del reporte pone lado a lado la CPU en un hilo, la CPU con hilos, la GPU y PyTorch en los mismos casos. De la CPU de este proyecto había mediciones parecidas, pero no esos casos exactos, y del
servidor con esa carga, ninguna. ¿Cuánto tarda, y cómo queda contra PyTorch en la CPU?

### Qué esperaba

Escrito antes de medir, con las entradas 9, 10 y 22 a la vista:

- **Un token más con el modelo entrenado:** entre 1,5 y 2,0 ms, igual con hilos que sin ellos, porque el motor no reparte un paso tan chico. PyTorch tarda 6,1: unas 3 veces más.
- **Con el modelo grande:** entre 55 y 60 ms en un hilo y unos 48 con hilos. Empate con PyTorch, que tarda 57.
- **El primer token del modelo grande:** entre 6 y 8 s en un hilo con 512 tokens y entre 25 y 35 con 2 048; con 16 hilos, 1,2 y 6,0 s. PyTorch gana por 2 a 3 veces.
- **El servidor con 16 clientes:** entre 500 y 600 tokens por segundo, casi lo mismo con hilos. PyTorch en la CPU hace 1 615: gana por unas 3 veces, porque hace las 16 secuencias en un mismo paso y este servidor,
  en la CPU, las hace de a una.

### Cómo se midió

`scoreboard_bench --side cpu` mide el motor de CPU en los casos de los escenarios S1, S2, S3 y S7, con la elección del token incluida, con un hilo y con 8 y 16. «Con hilos» es el más rápido de los dos. El servidor es
el mismo, con el motor de CPU detrás, que hace las secuencias de un paso una tras otra. Medianas de 10 corridas, que con un hilo y 2 048 tokens son 47 s cada una. Los tiempos de la GPU y de PyTorch son los de la entrada 23.

### Resultado

|  | Tamaño | CPU, un hilo | CPU, con hilos | GPU | PyTorch en CPU | PyTorch en GPU |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Un token más, modelo entrenado | lote 1, contexto 32 | 1,36 ms | 1,32 ms | 695 µs | 5,92 ms | 6,19 ms |
| Un token más, modelo entrenado | lote 1, contexto 256 | 1,69 ms | 1,69 ms | 745 µs | 6,12 ms | 6,02 ms |
| Un token más, modelo grande | lote 1, contexto 2 048 | 60,2 ms | 47,2 ms | 4,64 ms | 57,2 ms | 11,0 ms |
| Un token más, modelo grande | lote 16, contexto 2 048 | 991 ms | 768 ms | 28,0 ms | 207 ms | 35,8 ms |
| Primer token, modelo grande | largo 512 | 8,03 s | 1,15 s | 95,0 ms | 573 ms | 25,0 ms |
| Primer token, modelo grande | largo 2 048 | 47,0 s | 6,07 s | 480 ms | 2,20 s | 141 ms |
| Servidor con 16 clientes | prompt 64, 64 nuevos | 485 tokens/s | 576 tokens/s | 13 039 tokens/s | 1 615 tokens/s | 2 504 tokens/s |

- **Con una secuencia, la CPU de este proyecto le gana a PyTorch en la CPU** en el modelo entrenado, por 3,6 a 4,5 veces, y en el grande por 1,2.
- **Con el modelo entero y muchas filas gana PyTorch:** el primer token del modelo grande, por 2,0 a 2,8 veces, y el paso de 16 secuencias, por 3,7. Ahí las multiplica todas juntas, y este motor las hace de a una.
- **El servidor en la CPU entrega 576 tokens por segundo** y PyTorch en la CPU, 1 615: 2,8 veces más, por lo mismo.
- **Los hilos casi no ayudan al servidor en la CPU.** Sirven en los prompts, que son una parte chica: de 485 a 576 tokens por segundo.
- **La GPU contra la mejor CPU de este proyecto:** 23 veces en el servidor, 12 en el primer token y entre 1,9 y 27 al generar.

### Lo que salió mal

- **Hicieron falta tres tandas.** La primera se cortó: otro programa de la máquina empezó a usar la tarjeta y un núcleo, y se detuvo la medición para no molestarlo. En la segunda, los primeros casos salieron con hasta 34 % de
  dispersión: el antivirus de Windows estaba trabajando. La tercera, con la máquina quieta, tiene menos de 5,3 % en todos, y coincide al 1 a 4 % con la mitad limpia de la segunda. Es la que se versiona.
- **Ahora el script anota cada 5 segundos si alguien más usa la tarjeta,** y lo dice al terminar. Mirar solo antes de empezar no alcanzó.
- **El primer intento contaba la reserva de memoria.** El KV cache del modelo grande son 201 MB, y pedirlos de nuevo en cada corrida sumaba más de un segundo. PyTorch lo reserva una vez, fuera de lo que se mide, y ahora
  este caso hace lo mismo.

### Conclusión

| Qué | Esperaba | Medí |
|---|---|---|
| Un token más, modelo entrenado | de 1,5 a 2,0 ms, igual con hilos | 1,36 y 1,69 ms; con hilos, 1,32 y 1,69 |
| Un token más, modelo grande | de 55 a 60 ms; unos 48 con hilos | 60,2 y 47,2 ms |
| Primer token con 512 tokens | de 6 a 8 s; 1,2 con 16 hilos | 8,03 y 1,15 s |
| Primer token con 2 048 | de 25 a 35 s; 6,0 con 16 hilos | **47,0** y 6,07 s |
| El servidor | de 500 a 600 tokens/s; PyTorch, unas 3 veces más | 485 con un hilo y 576 con hilos; 2,8 veces |

Con 2 048 tokens un hilo tarda más de lo que calculé: esperaba que la forma rápida de las capas lineales rindiera como con el modelo chico, y con matrices que no entran en la caché rinde menos.

**En la CPU se repite lo de la GPU: este motor gana cuando hay poco trabajo por operación y PyTorch cuando hay mucho.** Y la tarjeta es lo que más cambia el resultado: 23 veces en el servidor.

### Siguiente

- Cerrar el reporte con esta tabla.

## 30. Repetir todo desde un cuaderno

- **Fecha:** 2026-12-18
- **Programas:** `notebooks/colab.ipynb`, `bench/run_all.sh` y `report/build.py --maquina`
- **Máquina:** `rtx3060ti`
- **Datos:** no se versionan: son una pasada de prueba de las mismas mediciones

### Pregunta

El enunciado pide un cuaderno de Colab que clone el repositorio, lo compile, corra las pruebas y vuelva a armar las tablas del reporte. ¿Se puede repetir todo desde cero, con un comando por paso, en otra máquina?

### Qué esperaba

Escrito antes de correrlo entero por primera vez, dentro del contenedor del proyecto y con 3 corridas por caso:

- **Compilar dos veces y correr las pruebas:** unos 10 minutos.
- **Todas las mediciones:** entre 40 y 60 minutos. Bajar de 20 corridas a 3 no lo acorta en proporción: en la GPU, la mayor parte de cada caso es el medio segundo que se hace trabajar a la tarjeta antes de medir.
- **Las 19 tablas** salen con los datos nuevos, sin tocar las del reporte.
- **Los números,** a menos del 10 % de los del reporte en la mayoría de los casos, que es lo que dan tan pocas corridas.
- **Algo va a fallar la primera vez.** Nunca se corrió todo seguido: cada medición se hizo en su momento, con el código de ese momento.

### Cómo se probó

El cuaderno se ejecutó entero, sin tocarlo, con `jupyter nbconvert --execute` dentro del contenedor del proyecto. Lo único distinto fue de dónde clona, una copia local del repositorio, y la carpeta de resultados. Parte de un
clon limpio: compila, prueba, descarga el corpus, arma los modelos, mide con `RUNS=3` y muestra las tablas.

No se ejecutó en Colab ni en una T4.

### Resultado

| Paso | Tiempo |
|---|---:|
| Clonar, compilar dos veces, las 62 pruebas dos veces, datos y modelos | 7 min |
| Las 34 mediciones | 91 min |
| Tablas, figuras, demo y PDF | 1 min |
| **Todo** | **1 h 39 min** |

Las tres mediciones más largas: los modelos grandes, 23 minutos; el tokenizador con hilos, 10; y los escenarios en la CPU, 10. Las tres son casi todo CPU.

- **Las 62 pruebas pasan** en las dos compilaciones, desde un clon limpio.
- **Salen las 19 tablas** y 43 figuras con los datos nuevos, sin tocar las del reporte. La primera vez salieron 18 tablas: está en «Lo que salió mal».
- **Los números se repiten.** De 4 093 casos que estaban en las dos mediciones, el cambio típico contra los del reporte es de 1,8 %; el 80 % queda a menos del 10 % y el 71 %, a menos del 5.

Los que más cambian son los de siempre: aprender los merges en un hilo, 22 % (la diferencia sin explicar de la entrada 20), y los pasos de decode de pocos microsegundos.

### Lo que salió mal

- **`nsys` no escribió una de las cuatro capturas y nadie se quejó.** Avisó «Wrong event order has been detected», dejó el archivo sin convertir y terminó como si nada. Después `nsys_summary.py` abrió un archivo que no existía, que
  SQLite crea vacío, y siguió sin datos. El resultado fue una tabla que no se podía armar, y el script de las figuras, que se cortó ahí y dejó sin dibujar las últimas ocho. Es el ajuste de WSL2 de la entrada 24, que convierte las marcas de tiempo
  con menos precisión: una de cada tantas capturas queda desordenada. Ahora `nsys_profile.sh` comprueba que la captura exista y la repite hasta tres veces, y el resumen se niega a leer una captura sin rangos. Al repetir salió bien.
- **La figura de los escenarios de otra máquina se dibujaba con los datos del reporte.** `plot_scoreboard.py` tenía la carpeta fija.
- **El PDF no se armaba.** El `pandoc` que instala `apt` en Ubuntu 20.04 y 22.04 no sabe escribir Typst. `build.py` usa ahora también el de `pip install pypandoc-binary`.
- **La prueba se interrumpió una vez.** Otro programa de la máquina empezó a usar la tarjeta a los 6 segundos de arrancar. Un script de resguardo detuvo la prueba, y volvió a empezar cuando la tarjeta quedó libre, una hora y veinte después. Por eso
  `run_all.sh` no repite lo que ya midió.

### Conclusión

| Qué | Esperaba | Medí |
|---|---|---|
| Compilar y probar | unos 10 minutos | 7, con los datos y los modelos incluidos |
| Todas las mediciones | de 40 a 60 minutos | **91**: las tres más largas son de CPU, y con 3 corridas siguen siendo largas |
| Las 19 tablas | todas | 18 la primera vez, 19 al corregir |
| Los números | a menos del 10 % en la mayoría | el 80 %; cambio típico, 1,8 % |
| Algo va a fallar | sí | cuatro cosas, ninguna en el motor |

**Lo que no se corre seguido no funciona seguido.** Cada pieza andaba por separado; las fallas estaban en las uniones, y en confiar en que una herramienta avisa cuando falla.

### Siguiente

- Correrlo una vez en Colab, con una T4.
- La demo.

## 31. La demo, grabada

- **Fecha:** 2026-12-18
- **Programas:** `tools/demo.sh` y `serve`
- **Máquina:** `rtx3060ti`
- **Datos:** [`docs/demo.mp4`](../docs/demo.mp4)

### Pregunta

¿Se ve en un minuto y medio, sin nadie al lado que lo explique, lo que el reporte dice del servidor: que el lote es lo que rinde y cuánto pone la tarjeta?

### Qué esperaba

Escrito en el guion antes de grabar, con los números de las dos corridas de prueba de la demo:

- **Escena 1,** 16 clientes y 16 lugares en la GPU: unos 15 900 tokens por segundo.
- **Escena 2,** los mismos clientes y un solo lugar: unos 1 420, once veces menos.
- **Escena 3,** como la primera y en la CPU: unos 640, 25 veces menos.
- **Las métricas en vivo** de la escena 1: entre 15 000 y 16 500 tokens por segundo.

### Cómo se grabó

- **La terminal es la del programa.** Una pseudo terminal corre `tools/demo.sh` dentro del contenedor, en la tarjeta, y guarda cada línea con el instante en que salió. El video
  se arma con eso, sin acelerar ni cortar.
- **Las pausas son las de quien presenta.** El programa espera un Enter antes de cada escena, y se manda después de 16 a 22 segundos.
- **Los subtítulos resumen el guion,** y sus números se leen de la misma grabación.

### Resultado

| Escena | Dura | Tokens por segundo | Lote medio | Primer token, la mitad antes de |
|---|---:|---:|---:|---:|
| 1. 16 lugares, GPU | 4,66 s | 15 953 | 15,65 de 16 | 2,24 s |
| 2. Un lugar, GPU | 6,81 s | 1 406 | 1,00 de 1 | 3,16 s |
| 3. 16 lugares, CPU | 5,72 s | 654 | 12,14 de 16 | 90 ms |

- **El video dura 1 minuto y 31 segundos.**
- **Con un solo lugar salen 11,3 veces menos tokens,** con la misma tarjeta y el mismo modelo.
- **Con la CPU, 24,4 veces menos.**
- **Las métricas en vivo** de la escena 1 van de 15 250 a 16 629 tokens por segundo, con 14 a 16 peticiones activas.
- **En la escena 3 el primer token llega enseguida:** son 32 peticiones, y 16 entran de entrada.

### Lo que salió mal

- **Las métricas en vivo contaban una petición de más.** La primera grabación decía «terminadas 625 de 641» y, tres líneas más abajo, «respuestas 640 de 640». La que sobraba
  es la petición corta que `serve` manda antes de empezar, para que el modelo esté cargado. Nadie lo había visto porque las mediciones leen el resumen y no las líneas en
  vivo. `MetricsPrinter` informa ahora lo que el servidor contó desde que se creó, y se grabó de nuevo.

### Conclusión

| Qué | Esperaba | Medí |
|---|---|---|
| Escena 1 | 15 900 tokens por segundo | 15 953 |
| Escena 2 | 1 420 | 1 406 |
| Escena 3 | 640 | 654 |
| Un lugar contra 16 | 11 veces menos | 11,3 |
| La CPU contra la GPU | 25 veces menos | 24,4 |
| Las métricas en vivo | de 15 000 a 16 500 | de 15 250 a 16 629 |

**Mirar la salida como la va a ver otro encuentra lo que las pruebas no miraban.** Los números eran los de siempre; lo que estaba mal era una cuenta en pantalla.

### Siguiente

- Nada más: es la última entrada.

## Cierre

Las entradas 1, 2, 3, 4, 11, 12 y 30 dejaron en «Siguiente» repetir algo en Colab, con una T4. No se hizo: la máquina de referencia del proyecto es la RTX 3060 Ti, y todas
las mediciones son de ahí. El cuaderno de la entrada 30 se ejecutó entero en esa máquina.

Lo demás que quedó sin hacer, con lo que se sabe de cada cosa, está en [«Limitaciones y qué sigue»](../report/09-limitaciones.md).
