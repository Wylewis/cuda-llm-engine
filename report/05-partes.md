# Las partes, paso a paso

## Las ideas del curso

| Dónde | Idea | Qué cambió |
|---|---|---|
| Capa lineal | Producto de matrices: que los hilos de un warp lean juntos, cuadrados en memoria compartida, acumular en registros | 11 veces con 256 filas; 40 en la capa de los modelos grandes |
| LayerNorm | Reducción dentro de un warp con `shfl` | De 168,7 a 8,5 µs con 256 filas |
| Atención | Fusionar kernels; una reducción que no guarda la matriz | 4,0 veces con 2 048 posiciones, y 268 MB menos por secuencia |
| Convolución causal | Estencil con halo hacia atrás | El halo son 3 filas que viajan en el KV cache |
| Elegir el par de BPE | Reducción con un desempate fijo | 0,1 ms por merge sobre un millón de contadores |
| Contar pares | Histograma con sumas atómicas | 20 sumas por nanosegundo |
| Reescribir el texto | Compactación con suma de prefijos | El texto nuevo, sin huecos y en orden |
| Sampling | Bitonic sort en memoria compartida | 64 filas en el tiempo de una |
| Motor de CPU | Un pool de hilos propio, falso compartido, umbral para repartir | 5,5 veces en el prefill y nada en el decode |
| BPE con hilos | Tablas privadas y reducción al final | 5 veces con 8 hilos |
| Servidor | Productor y consumidor, futures, atómicos, espera con límite | 0,12 % del tiempo de un paso con 64 peticiones |

## El motor de CPU

Las capas lineales eran el 92 % del tiempo de un paso de decode. Cambiar el orden de los lazos, de sumar sobre una
salida a repartir cada entrada sobre todas, las hizo 8 veces más rápidas en un hilo y con los mismos bits, porque el
compilador puede usar las instrucciones de a 4 valores.

Los hilos ayudan al prefill y no al decode. Con 256 tokens, 16 hilos son 5,5 veces más rápidos que uno. En un
paso de una sola secuencia cada operación dura entre 6 y 41 µs, y despertar a un hilo más cuesta 52.

![Cuántas veces más rápido es el prefill según la cantidad de hilos, para prompts de 8 a 256 tokens](../results/rtx3060ti/engine_threads_prefill_scaling.png)

## La capa lineal en la GPU

En la primera versión cada hilo calcula una salida entera y lee su propia fila de la matriz, lejos de la de su vecino.
Los pasos:

1. **`warp`**: los 32 hilos de un warp se reparten una salida y leen 32 pesos seguidos.
2. **`tiled`**: cada bloque copia un cuadrado de los datos a la memoria compartida.
3. **`registers`**: cada hilo acumula 4 × 4 salidas en registros, y cada valor leído se usa 64 veces.

{{tabla lineal}}

![Tiempo en la GPU de la capa lineal de 1024 a 4096, con cada paso de optimización](../results/rtx3060ti/gpu_linear_big.png)

Con una fila alcanza con repartir la suma: lo que frenaba era que cada hilo hiciera sus productos en serie. Con muchas
filas lo que vale es volver a usar lo que se lee. `tiled` no gana casi nunca: es un paso intermedio que copia los datos
y los usa una sola vez.

## LayerNorm y atención

El LayerNorm usaba un hilo por fila: las 256 filas quedaban en un solo multiprocesador de los 38. Con un warp por fila,
que junta sus sumas con `shfl`, pasa de 168,7 µs a 8,5 dentro del prefill.

La atención eran tres kernels que se pasaban la matriz de puntajes por la memoria global. Ahora es uno que hace el
softmax sobre la marcha: lleva el mayor puntaje visto y la suma de los demás, y si aparece uno mayor reescala lo que
tenía.

{{tabla atencion}}

![Tiempo de la atención completa con d_model 1024: con la matriz de puntajes en memoria y sin ella](../results/rtx3060ti/gpu_attention_opt.png)

## Desde cuándo conviene cada operación

Con los kernels optimizados, solos y contando subir sus datos y bajar el resultado. «Desde» es la menor cantidad de filas con que la GPU le gana
a la mejor CPU en esa y en todas las que siguen:

{{tabla cruces}}

![Las curvas de cruce de cada operación con el modelo entrenado](../results/rtx3060ti/gpu_crossover.png)

Una ida y vuelta cuesta 62 µs aunque no se mueva casi nada. El LayerNorm, la convolución y los embeddings hacen tan pocas cuentas por valor
que copiarlo cuesta más que calcularlo en la CPU: con copias no convienen nunca. Las capas lineales del modelo grande convienen desde la primera
fila. Por eso el motor deja todo en la tarjeta, y lo único que viaja en cada paso son los tokens.

![Las curvas de cruce de cada operación con el modelo grande](../results/rtx3060ti/gpu_crossover_big.png)

## El motor entero

El tiempo hasta el primer token, agregando una optimización por vez:

{{tabla prefill}}

![Tiempo hasta el primer token en la GPU, agregando una optimización por vez](../results/rtx3060ti/gpu_prefill_opt.png)

Y el de cada token siguiente:

{{tabla decode}}

![Tiempo de generar un token en la GPU, agregando una optimización por vez](../results/rtx3060ti/gpu_decode_opt.png)

Sin el KV cache cada token nuevo vuelve a procesar toda la secuencia: con 255 tokens de contexto son 3,15 ms en lugar de 0,73. Con el
cache, el paso casi no depende del contexto, y con una ventana de 64 no depende nada: 0,67 ms.

Cada optimización ayuda donde manda. En el prefill de 256, la capa lineal saca 14,9 ms, el LayerNorm 2,9 y la atención
1,5. En el decode, quitar 36 lanzamientos saca casi tanto como la atención y el LayerNorm juntos: de los 69 kernels que
quedan, cada uno tarda 9,6 µs y lanzar uno vacío cuesta 7,1.

## Varias secuencias en un mismo paso

Si un paso es casi todo lanzar kernels, lo que queda es hacer más trabajo en cada lanzamiento:

{{tabla lote}}

![Tiempo de agregar un token a cada secuencia: todas en un mismo paso, o de a una](../results/rtx3060ti/gpu_batch.png)

## Los modelos grandes

Con `d_model` 1 024, 12 capas y 2 048 posiciones son 154 millones de parámetros. Los pesos son al azar, los mismos que usa
PyTorch:

{{tabla grande}}

![Tiempo hasta el primer token del modelo de 154 millones de parámetros, según el largo del prompt](../results/rtx3060ti/scale_prefill.png)

![Tiempo de generar un token con el modelo de 154 millones de parámetros, según el contexto](../results/rtx3060ti/scale_decode.png)

Aquí la ventana sí se nota: con el contexto lleno, un paso baja de 4,56 a 2,46 ms con una ventana de 128.

La primera versión pierde aquí hasta contra la CPU, porque sus hilos leen la matriz a saltos y las matrices ya no entran en la
caché. El paso de decode deja de ser lanzar kernels: solo leer los 618 MB de pesos cuesta 1,5 ms. Por eso el lote rinde
menos, 2,6 veces con 16 secuencias contra 14 con el modelo chico.

## El sampling

Con top-p = 0,9, desde los logits en la GPU hasta los tokens en la CPU:

{{tabla sampling}}

![Tiempo de elegir el próximo token con top-p = 0,9 en la CPU y en la GPU, según las filas](../results/rtx3060ti/gpu_sampling.png)

En la CPU un montículo saca solo los tokens que se usan y es más rápido que ordenar los 1 024. En la GPU cada bloque
ordena una fila en su memoria compartida. El kernel tarda casi lo mismo con 1 fila que con 64, y las copias cuestan más
que él: con una fila gana la CPU; con 64, la GPU por 14,7 veces.

## El tokenizador

{{tabla bpe}}

![Tiempo de aprender 768 merges del corpus y de codificarlo entero, según los hilos](../results/rtx3060ti/bpe_threads.png)

![Tiempo de codificar un texto según su tamaño, en la CPU y en la GPU](../results/rtx3060ti/gpu_bpe.png)

Con hilos, cada uno conserva su pedazo del texto y lo acorta en su lugar, sin juntarlos entre merge y merge. Aprender
deja de mejorar en 8 hilos: cada uno tiene su tabla de 4 MB y las 16 juntas no entran en la caché.

En la GPU, volver a contar el texto entero en cada merge ya es 5,9 veces más rápido que los 16 hilos haciendo lo mismo.
Corregir solo los pares que cambiaron ahorra otro 35 %. Desde ahí manda reescribir el texto, que es el 81 % del tiempo.

Contra la biblioteca `tokenizers` de Hugging Face, que corre en la CPU:

{{tabla tokenizers}}

Con los mismos merges da exactamente los mismos 6 502 281 tokens, y codifica un 22 % más rápido que este proyecto con 16 hilos. Al aprender, la GPU le
gana por 2,2 veces, no más, porque la biblioteca hace mucho menos trabajo. El corpus tiene 5,4 millones de palabras y solo 13 127 distintas: las cuenta
una vez y aplica cada merge sobre 91 KB en lugar de 22 MB. A cambio, ningún merge suyo puede cruzar un espacio.

## El servidor

El planificador agrega 1,7 µs a un paso con 64 peticiones que tarda 1 482: el 0,12 %. Contar cada token con un atómico
o con un mutex casi no cambia nada, porque los cuenta un solo hilo. La diferencia aparece si muchos escriben el mismo
contador:

{{tabla contadores}}

![Tiempo de que cada hilo sume una vez en el contador de métricas, según cuántos hilos suman](../results/rtx3060ti/server_overhead.png)

Que las peticiones entren y salgan entre pasos, en lugar de esperar a que termine el lote entero:

{{tabla lote_continuo}}

![Cuánto espera cada respuesta con 64 clientes, según los lugares del lote](../results/rtx3060ti/server.png)

Cómo se reparte la espera, petición por petición:

![Qué parte de las peticiones ya recibió su respuesta, según cuántos clientes hay](../results/rtx3060ti/server_latency.png)

El largo pedido explica casi todo: con 64 clientes, el 94 % de la diferencia entre una respuesta y otra es cuántos tokens generó. El primer token llega
en escalones de 0,8 ms, uno por cada prefill que hay delante, y la peor espera es la del arranque, cuando entran todos a la vez. El 14 % de las
peticiones no genera nada: su prompt termina en punto, y el modelo aprendió que un punto sin espacio detrás cierra el cuento.
