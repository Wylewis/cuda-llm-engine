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
