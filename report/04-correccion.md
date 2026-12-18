# Corrección

## Contra PyTorch

`reference_test` y `gpu_reference_test` comparan, para cada prompt de referencia, los logits de la última posición y
los tokens generados con los de PyTorch. Además del modelo entrenado hay tres modelos mínimos con pesos al
azar, que cubren lo que el entrenado no usa: la ventana deslizante, otra cantidad de cabezas y otros anchos de la
convolución.

| Motor | Modelo | Mayor error en los logits | Relativo al mayor logit | Tokens iguales |
|---|---|---:|---:|---:|
| CPU | El entrenado, 5 prompts | 1,4 · 10⁻⁵ | 8,9 · 10⁻⁷ | 201 de 201 |
| CPU | Tres mínimos, 12 prompts | 6,0 · 10⁻⁸ | 2,4 · 10⁻⁷ | 150 de 150 |
| GPU, primera versión | El entrenado, 5 prompts | 1,2 · 10⁻⁵ | 8,3 · 10⁻⁷ | 201 de 201 |
| GPU, primera versión | Tres mínimos, 12 prompts | 6,0 · 10⁻⁸ | 2,4 · 10⁻⁷ | 150 de 150 |

También coinciden los modelos grandes con pesos al azar, de hasta 154 millones de parámetros, 12 capas y 2 048 posiciones,
con y sin ventana. La CPU da 1 005 de 1 005 tokens con cinco modelos, y la GPU 804 de 804 con cuatro, tanto con la primera
versión de los kernels como con los optimizados. El error relativo es de 2,5 · 10⁻⁶ como mucho.

La tolerancia es 10⁻⁴ de error absoluto y 10⁻⁵ relativo, diez veces más estricta que lo que propone el enunciado.
Se puede exigir porque el motor hace las mismas operaciones que PyTorch y solo cambia el orden de las sumas. Los
kernels optimizados pasan la misma prueba, con 1,9 · 10⁻⁵ de diferencia contra los logits de la CPU.

## Las pruebas

Son 60 y corren con `ctest`. Las que comparan un kernel con la CPU exigen los mismos bits en la emulación. En la GPU
no pueden, porque `nvcc` funde cada multiplicación con la suma que le sigue: ahí la prueba calcula, para cada salida,
cuánto puede apartarse según cuántos redondeos tiene su cuenta.

| Qué | Cómo se comprobó |
|---|---|
| Sampling | La CPU y la GPU eligen el mismo token en 4 206 de 4 206 filas |
| Tokenizador | Con hilos y en la GPU, los mismos 768 merges y los mismos 6 502 281 tokens que en un hilo. La biblioteca `tokenizers`, con esos merges, da los mismos tokens |
| Lote | Tres secuencias de distinto largo, una que sale por la mitad y un cache reusado dan los logits de la CPU |
| Servidor | 200 peticiones de 8 clientes reciben lo mismo que de a una; el orden en que entran y salen del lote es el esperado |
| Carreras | ThreadSanitizer sobre el servidor, el tokenizador con hilos y los kernels en emulación: ninguna |
| Memoria de la GPU | `compute-sanitizer` sobre las pruebas de GPU: 0 errores |

**Las pruebas también se probaron.** En cada parte se introdujeron errores a propósito, uno por vez, para ver si alguna
prueba fallaba: la GELU aproximada, una clave de más en la ventana, dos respuestas cruzadas en el servidor, un
desempate al revés en el tokenizador. Los que se escapaban mostraban una prueba débil, y se reforzó. Así se encontró
que el servidor podía perder un lugar sin que nadie lo notara.
