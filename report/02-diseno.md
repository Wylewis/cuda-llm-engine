# Diseño

## Las partes

| Parte | Dónde está | Qué hace |
|---|---|---|
| Tokenizador | `src/tokenizer/` | BPE a nivel de bytes, en un hilo, con varios y en la GPU |
| Motor de CPU | `src/engine/cpu_*` | El forward del modelo en un hilo, que es la referencia, y con varios |
| Motor de GPU | `src/engine/gpu_*.cu` | La primera versión de cada kernel, las optimizadas y el paso de varias secuencias |
| Sampling | `src/engine/sampling.*`, `gpu_sampling.*` | El más probable, temperatura, top-k y top-p |
| Servidor | `src/server/` | La cola, el planificador, las métricas |
| Mediciones | `bench/`, `results/` | Un programa por pregunta, sus datos y sus figuras |

Cada kernel de GPU tiene su versión de CPU y una prueba que las compara. Las versiones anteriores de cada
optimización siguen en el código, porque así se mide en la misma corrida cuánto aporta cada paso.

Los mismos archivos `.cu` se compilan con `nvcc` o, sin GPU, como C++ sobre la emulación del curso, donde cada hilo
de un bloque es un hilo de CPU. Eso permitió escribir casi todo en una computadora sin tarjeta NVIDIA y correr
ThreadSanitizer sobre los kernels.

## Cómo están los datos en la memoria

**Los pesos** se guardan por filas, una fila por salida: `[salida × entrada]`. Es lo que necesita la GPU para que los
32 hilos de un warp lean 32 pesos seguidos. La forma rápida de CPU usa la matriz traspuesta, porque recorre una
entrada sobre todas las salidas.

**El KV cache** es un solo arreglo por secuencia. Va capa tras capa, y dentro de cada una están las claves, los valores
y las tres últimas filas que necesita la convolución. Claves y valores son `[cabeza][posición][dimensión]`: una
cabeza recorre sus posiciones en lugares seguidos de la memoria. Con el modelo entrenado ocupa 3,16 MB por
secuencia, y reserva el contexto entero aunque la secuencia sea corta.

**Un lote** no junta los caches. Cada paso sube una tabla con una fila por secuencia: el puntero a su cache, su posición y
su token. Así una petición entra o sale del lote sin mover los datos de las demás.

## Los hilos del servidor

| Hilo | Qué hace | Con qué se sincroniza |
|---|---|---|
| Cada cliente | Pasa su prompt a tokens, lo encola y espera la respuesta | El mutex de la cola, para entrar; un `std::future`, para esperar |
| El planificador | Es el único que usa la GPU: prefill, paso de decode, entrega | Duerme en una `condition_variable` solo cuando no hay nada activo |
| El que escribe las métricas | Lee los contadores cada cierto tiempo | Lee atómicos; duerme con una espera con límite para poder cerrarse enseguida |

En cada vuelta el planificador toma las peticiones que entren en los lugares libres, hace el prefill de cada una,
hace un paso de decode para todas las activas y entrega las que terminaron. Nadie gira esperando.

## Las decisiones importantes

| Decisión | Qué más se consideró | Por qué |
|---|---|---|
| Un KV cache separado por secuencia, con un puntero por fila | Un solo arreglo con todas las secuencias | Entrar y salir del lote no mueve datos |
| El número al azar sale de la semilla y la posición | Un generador con estado por petición | La CPU y la GPU eligen lo mismo, y el texto no depende de con quién compartió el lote |
| El fin de texto es el byte 0 | Un token especial aparte | El vocabulario de 1 024 son los 256 bytes y 768 merges: no queda lugar |
| El kernel de la capa lineal se elige por cantidad de salidas | Uno solo para todos los tamaños | Con una fila gana repartir la suma; con muchas, reutilizar lo leído |
| El decode de CPU, en un hilo | Repartir cada operación | Despertar a otro hilo cuesta más que la operación |
| Los prompts se codifican en el hilo del cliente | En la GPU o en el planificador | Cuesta 0,05 ms en la CPU contra 52 en la GPU, y no detiene al planificador |
| Métricas con atómicos | Un mutex | Quien lee nunca detiene al planificador; el costo da casi igual |
| Opciones fijas: `-O3 -ffp-contract=off -falign-loops=64` | `-march=native` | Los mismos bits en cualquier compilador, y tiempos que no dependen de dónde cayó el código |
