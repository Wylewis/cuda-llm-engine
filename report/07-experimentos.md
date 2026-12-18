# Los experimentos que más enseñaron

Cada medición empezó con una pregunta y con lo que se esperaba, escrito antes de medir. Todas las entradas están completas
en el capítulo 10. Estas son las que cambiaron el rumbo.

**Cuánto cuesta lanzar un kernel** (entrada 1). Entre 7 y 8,5 µs aunque no haga nada, y unos 30 cada copia. De ahí salieron
dos decisiones: los datos viven en la GPU, y en el decode importa más cuántos kernels se lanzan que lo rápido que es cada
uno. La entrada 15 lo confirmó: con todo optimizado, un paso de decode es casi solo lanzar kernels.

**Los hilos no ayudan al decode, y no por lo que se creía** (entradas 9 y 10). Se esperaba que el límite fuera traer los
pesos de la memoria. El límite era despertar a los hilos: 52 µs para repartir operaciones que duran entre 6 y 41.

**La primera versión de GPU apenas empata** (entradas 11 y 12). Con 256 filas la capa lineal rendía lo mismo que 8 hilos de
CPU. Dos kernels de la atención con los mismos productos tardaban 14,7 y 3,3 ps por producto, según leyeran separado o
seguido. Eso mostró por dónde empezar a optimizar. Con ese número se estimó que el prefill bajaría de 22,5 a unos 9 ms, y
bajó a 7,6.

**Medir partes sueltas predice el todo.** La suma de los kernels medidos solos predijo el prefill entero con 2 % de error.
Sirvió para estimar cada optimización antes de escribirla.

**El lote es casi gratis hasta 16** (entrada 17). Un paso con 16 secuencias tarda 20 % más que con una. Confirmó que el paso era
lanzar kernels, y justificó el servidor.

**Las sumas atómicas no eran el problema** (entrada 21). Se esperaba que volver a contar todo en cada merge fuera diez veces más
lento que corregir la tabla. La diferencia fue de 35 %: la tarjeta hace 20 sumas atómicas por nanosegundo.

**Bloques chicos en la CPU: más lento con un hilo y más rápido con 16** (entrada 20). Un hilo no llega al límite de la memoria, y
partir el texto solo agrega trabajo. Con 16 sí se acercan, y conviene no salir de la caché.

**Que la tarjeta esté ocupada no quiere decir que rinda** (entradas 24 y 25). Con el modelo grande y 16 secuencias el motor la tiene al 98 % y
tarda el doble que PyTorch, que la tiene al 30. La línea de tiempo dice cuándo trabaja; el roofline, si lo hace bien. Esa capa lineal llega al
8 % de lo que permite la memoria, y con una sola secuencia, al 93.

**La ventaja de 20 veces no era justa** (entrada 27). El escenario del curso le pasa el corpus a `tokenizers` en un solo texto, y así no puede usar
sus hilos. Con los cuentos por separado aprende los merges en 1,1 s. Trabaja solo con las 13 127 palabras distintas, que son 91 KB de los 22 MB: elegir
mejor qué calcular valió más que la tarjeta.

**Graficar todas las peticiones mostró lo que los percentiles tapaban** (entrada 28). Una de cada siete volvía vacía, porque su prompt termina en
punto y el modelo aprendió que un punto sin espacio cierra el cuento.

## Qué tan buenas fueron las estimaciones

Los tiempos del motor completo cayeron casi siempre dentro del rango, porque se calculaban con kernels ya medidos. Se
falló sobre todo hacia el lado optimista con los kernels nuevos, y hacia el pesimista con lo que nunca se había medido,
como las sumas atómicas o la función `erf`.
