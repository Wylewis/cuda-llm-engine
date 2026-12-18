# Análisis

Las siete preguntas del enunciado.

## 1. El roofline

La tarjeta lee 422 GB/s y hace 17 608 GFLOP/s, medidos con un kernel que solo lee y otro que solo calcula. Por debajo de 42 operaciones por
byte manda la memoria, y por encima, el cálculo. Los bytes son los que cada operación no puede evitar, y los tiempos, los de los kernels
dentro de una pasada real:

{{tabla roofline}}

![Cada operación del motor en el roofline](../results/rtx3060ti/roofline.png)

**Qué frena la memoria.** Todo el decode. Las capas lineales de una secuencia usan cada peso una sola vez: media operación por byte. Con el modelo
grande llegan al 93 % del techo, y ya casi no hay qué optimizar en ese kernel.

**Qué frena el cálculo.** Las capas lineales del prefill y la atención del prefill grande, que reutilizan cada dato cientos de veces. Llegan al 11 y
al 4 %. Una parte es que los kernels leen de más: con cuadrados de 64 × 64 la capa lineal hace 16 operaciones por byte y no 256, y eso baja su
techo a 6 750 GFLOP/s.

**Qué no frena ninguno de los dos.** El LayerNorm y la convolución con pocas filas. Son tan chicos que terminan antes de ocupar la tarjeta.

## 2. Prefill contra decode

Con 256 tokens el prefill cuesta 12 µs por token; un paso de decode de una secuencia, 726. La diferencia es cuánto
trabajo lleva cada lanzamiento. El prefill multiplica la matriz de pesos por 256 filas y reutiliza cada peso 256 veces.
El decode la multiplica por una fila: lee los 5 millones de pesos para usarlos una vez, y casi toda la tarjeta espera.

![El servidor con una petición y con 16, del submit al último token](../results/rtx3060ti/timeline_run.png)

La línea de tiempo le pone números. En un paso de una secuencia la tarjeta calcula el 37 % del tiempo: cada kernel dura 4,5 µs y el
siguiente llega 7,5 después. En un prefill de 64 tokens calcula el 78 %. Las copias son el 0,2 %.

Agrupar 64 secuencias baja el costo a 23 µs por token con poco contexto, porque las capas lineales vuelven a tener
muchas filas con los mismos pesos. A la atención no la ayuda igual: cada secuencia lee sus propias claves y valores, y
ahí no se comparte nada. En el roofline, con 16 secuencias las lineales pasan de 0,5 a 7,8 operaciones por byte y la atención se queda en
0,5. Igual le sirve de otra manera: ocupa mejor la tarjeta y pasa del 19 al 84 % de su techo. Se ve también al crecer el contexto de 32 a 255 tokens: el paso de una secuencia tarda 4 % más, y el
de 128, 43 %.

## 3. Qué ahorró fusionar la atención

En bytes, la matriz de puntajes: 1 MB por secuencia con el modelo entrenado y 268 MB con 2 048 posiciones y 16 cabezas.
En tiempo, entre 3 y 5 veces. Importa en todos los largos, por motivos distintos: con un token se ahorran dos
lanzamientos, 22,2 contra 7,4 µs; con 2 048 se ahorra escribir y volver a leer la matriz, 54,4 contra 13,6 ms.

## 4. La ventana y la convolución

Al pasar de 1 024 a 2 048 posiciones, la atención completa de la primera versión tarda 4,27 veces más y la de ventana
128, 2,26: una crece con el cuadrado y la otra en proporción. Con 2 048 posiciones y el kernel fusionado, la ventana
baja de 13,6 a 1,57 ms. En el modelo grande entero eso es un tercio menos de prefill y casi la mitad de decode.

La convolución mira 3 filas hacia atrás. Dentro de un prompt son las filas anteriores; en el decode viajan en el KV cache
y ocupan 18 KB por secuencia. Como kernel propio no vale la pena: tarda entre 7,2 y 7,4 µs con cualquier tamaño, que es
lo que cuesta lanzarlo. Conviene fusionarla con la suma que le sigue, y en el paso de decode también con la actualización
de su historial.

## 5. Contra PyTorch

La tabla de escenarios está en el capítulo 1 y el detalle, en la entrada 23 del registro.

**Dónde gana PyTorch, y qué tiene que a este motor le falta.** Gana en los prompts largos del modelo grande, de 3,4 a 3,8 veces, y
en la atención completa, de 2,5 a 4,9. Su ventaja es el producto de matrices. Estas son las capas lineales sueltas:

{{tabla pytorch_kernels}}

Con muchas filas cuBLAS llega al 51 % de lo que la tarjeta puede calcular y el motor al 12. Cada bloque del motor cubre 64 × 64 salidas y usa 64 veces
cada valor que lee. Al ritmo de cuBLAS eso pediría 560 GB/s, más de lo que da la memoria: hacen falta cuadrados más grandes.

**Dónde gana el motor, y qué hace que PyTorch no.** En el decode, porque junta operaciones en un kernel y las lanza desde C++. Sumar
dos números en PyTorch cuesta 13,8 µs, el doble que lanzar un kernel. En la atención con ventana, porque recorre solo la banda y
PyTorch recibe la máscara entera. En elegir el token, que es un kernel y no nueve operaciones. Y en servir a varios clientes, por
lo mismo que en el decode.

**Qué cambió `torch.compile`.** Bajó a la mitad el paso de una secuencia del modelo chico y un 30 % el del grande. Lo demás cambió
poco o empeoró. Avisa que con este modelo no puede usar los grafos de CUDA, que es lo que quitaría el costo de cada lanzamiento.

**Qué muestran las líneas de tiempo.** Un prompt de 64 tokens y 64 más, con Nsight Systems:

{{tabla lineas_de_tiempo}}

![Un paso de decode del motor y de PyTorch, kernel por kernel](../results/rtx3060ti/timeline_step.png)

Con el modelo entrenado PyTorch lanza 3,5 veces más kernels y deja la tarjeta parada el 92 % del tiempo. `torch.compile` junta
operaciones, lanza la mitad y tarda la mitad.

Con el modelo grande y 16 secuencias pasa lo contrario. El motor tiene la tarjeta ocupada el 98 % del tiempo y tarda el doble que PyTorch,
que la ocupa el 30. No le falta trabajo, lo hace mal: sus capas lineales tardan 18,3 ms por paso y las de PyTorch 2,2. El motor tiene un buen kernel para
una fila y otro para 64 o más, y ninguno para 16. La tabla de escenarios no lo muestra porque mide ese caso con el contexto lleno, donde la
atención con máscara de PyTorch tarda tanto que lo tapa.

![La capa lineal de 1 024 a 4 096 según las filas, en el motor y en PyTorch](../results/rtx3060ti/roofline_linear.png)

En el roofline se ve dónde se separan: con una fila los dos están contra el techo; con 16, PyTorch llega al 64 % y el motor al 14.

## 6. CPU contra GPU de punta a punta

Los tiempos del motor incluyen subir los tokens y bajar los logits. Con la versión optimizada la GPU gana desde un prompt
de un token: 0,66 contra 1,44 ms. Con la primera versión recién empataba con 4. La ventaja está entre 11 y 12 veces
desde los 32 tokens.

Con 2 048 tokens y el modelo de 154 millones de parámetros, la GPU da el primer token en 0,49 s y la CPU con 16 hilos en 6,0:
12 veces. En el decode son entre 11 y 15 veces, contra 2,2 a 2,6 con el modelo chico: ahí cada kernel ya tiene trabajo.

Contra un solo hilo, que es el punto de partida, ese primer token pasa de 47 s a 0,48: 98 veces. Y agrupar es lo que más separa a la
tarjeta de la CPU. Con 16 secuencias el servidor entrega 13 039 tokens por segundo y con el motor de CPU detrás, 576: 23 veces. La tabla
principal del capítulo 1 tiene los demás casos.

## 7. El tokenizador y el servidor

**Conviene en la GPU** aprender los merges, 9 veces más rápido que con 16 hilos. **Conviene poco** codificar el corpus
entero, 1,4 veces. **No conviene** codificar un prompt: son 768 merges y cada uno lanza tres kernels, 52 ms contra 0,05.
Esas 9 veces son contra el mismo algoritmo. `tokenizers`, que trabaja solo con las palabras distintas, queda a 2,2 de la GPU sin salir
de la CPU.

**Dónde pasa su tiempo una petición.** Sola, con un prompt de 64 tokens y 64 más, tarda 51 ms bajo el perfilador: 0,2 en pasar el texto a
tokens, 2 en el prefill y 48 en los 63 pasos de decode. No espera en ninguna cola. Con 16 a la vez son 84 ms: los 16 prefill, de a uno,
se llevan 23, y los pasos, 58.

Con 16 clientes la mitad de las peticiones espera en la cola menos de 0,9 ms, recibe su primer token antes de 1,8 y
termina antes de 55: casi todo es generar los demás tokens. Con más clientes que lugares cambia del todo. Con 64
clientes y 16 lugares, el 78 % del tiempo es cola.

Cuando los 64 tienen lugar, el 40 % del tiempo son prefill, que se hacen de a uno mientras los demás esperan. La cuenta
cierra: cada uno tarda 0,83 ms y una respuesta media tiene 47,7 tokens, 17,4 µs de los 43,4 que cuesta cada token.

La espera es pareja. Petición por petición, el 94 % de la diferencia entre una y otra es cuántos tokens generó, y la peor tarda 1,2 veces lo
que la del 95 %. Una de cada siete de esa carga no genera nada, porque su prompt termina en punto (capítulo 3), y baja esas medianas: sin
ellas, la mitad con 64 clientes es 151 ms y no 129.
