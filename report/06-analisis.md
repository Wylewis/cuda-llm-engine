# Análisis

Las siete preguntas del enunciado. Dos dependen de mediciones que todavía no se hicieron y quedan señaladas.

## 1. El roofline

**Pendiente: es sobre la T4, y falta medir ahí.** Lo que se sabe en la RTX 3060 Ti es que el kernel más rápido, la capa
lineal grande con 2 048 filas, llega a 2 076 GFLOP/s con la tarjeta fría: el 13 % de lo nominal. Una lectura simple de memoria llega a
412 GB/s, el 92 %.

## 2. Prefill contra decode

Con 256 tokens el prefill cuesta 12 µs por token; un paso de decode de una secuencia, 726. La diferencia es cuánto
trabajo lleva cada lanzamiento. El prefill multiplica la matriz de pesos por 256 filas y reutiliza cada peso 256 veces.
El decode la multiplica por una fila: lee los 5 millones de pesos para usarlos una vez, y casi toda la tarjeta espera.

Agrupar 64 secuencias baja el costo a 23 µs por token con poco contexto, porque las capas lineales vuelven a tener
muchas filas con los mismos pesos. A la atención no la ayuda igual: cada secuencia lee sus propias claves y valores, y
ahí no se comparte nada. Se ve al crecer el contexto de 32 a 255 tokens: el paso de una secuencia tarda 4 % más, y el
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

**Pendiente.** Los resultados se compararon y son iguales; los tiempos, no.

## 6. CPU contra GPU de punta a punta

Los tiempos del motor incluyen subir los tokens y bajar los logits. Con la versión optimizada la GPU gana desde un prompt
de un token: 0,66 contra 1,44 ms. Con la primera versión recién empataba con 4. La ventaja está entre 11 y 12 veces
desde los 32 tokens.

Con 2 048 tokens y el modelo de 154 millones de parámetros, la GPU da el primer token en 0,49 s y la CPU con 16 hilos en 6,0:
12 veces. En el decode son entre 11 y 15 veces, contra 2,2 a 2,6 con el modelo chico: ahí cada kernel ya tiene trabajo.

## 7. El tokenizador y el servidor

**Conviene en la GPU** aprender los merges, 9 veces más rápido que con 16 hilos. **Conviene poco** codificar el corpus
entero, 1,4 veces. **No conviene** codificar un prompt: son 768 merges y cada uno lanza tres kernels, 52 ms contra 0,05.

Con 16 clientes la mitad de las peticiones espera en la cola menos de 0,9 ms, recibe su primer token antes de 1,8 y
termina antes de 55: casi todo es generar los demás tokens. Con más clientes que lugares cambia del todo. Con 64
clientes y 16 lugares, el 78 % del tiempo es cola.

Cuando los 64 tienen lugar, el 40 % del tiempo son prefill, que se hacen de a uno mientras los demás esperan. La cuenta
cierra: cada uno tarda 0,83 ms y una respuesta media tiene 47,7 tokens, 17,4 µs de los 43,4 que cuesta cada token.
