# Resumen

TinyLLM lleva un texto desde los bytes hasta la respuesta de un modelo de lenguaje, con todo escrito desde
cero en C++ y CUDA: el tokenizador, el motor, la elección del próximo token y un servidor que atiende a muchos
clientes con una sola GPU. El modelo es un transformer de 5,08 millones de parámetros, entrenado con cuentos
cortos en inglés. El motor da los mismos 351 tokens que PyTorch en los 17 prompts de referencia.

Todo se midió en una RTX 3060 Ti con un Ryzen 7 3700X, de 8 núcleos y 16 hilos. «CPU directa» es la versión
más simple en un hilo; «mejor CPU», la más rápida de las que se escribieron, con la mejor cantidad de hilos.

{{tabla resumen}}

La CPU, la GPU y PyTorch en los mismos casos. «CPU, con hilos» es el más rápido entre 8 y 16:

{{tabla principal}}

El servidor, con clientes que mandan una petición tras otra:

{{tabla servidor}}

Contra PyTorch, en los siete escenarios del enunciado. Más de 1 en las dos últimas columnas quiere decir que el motor es
más rápido:

{{tabla pytorch}}

![Cuántas veces más rápido es cada uno en los siete escenarios](../results/rtx3060ti/scoreboard.png)

**El veredicto:**

- **La GPU conviene cuando tiene mucho trabajo por cada kernel que se lanza.** Lanzar uno cuesta 7 µs aunque no
  haga nada, y un paso de una sola secuencia es casi todo eso.
- **La primera versión correcta no alcanza.** En el prefill de 256 tokens le ganaba a la CPU por 1,5 veces, y en
  el paso de decode perdía. Optimizada gana por 10,7 y por 2,6.
- **Agrupar peticiones es lo que hace rendir a la tarjeta.** Con 64 secuencias en un mismo paso salen 32 veces más
  tokens por segundo que haciéndolas de a una.
- **Con un modelo grande, optimizar decide el resultado.** Con 154 millones de parámetros y 2 048 tokens la versión
  optimizada es 12 veces más rápida que la CPU con 16 hilos; la primera versión, dos veces más lenta.
- **Contra PyTorch, el motor gana donde hay poco trabajo por operación y pierde donde hay mucho.** Con una secuencia genera tokens entre
  2,4 y 8,9 veces más rápido, y sirve a 16 clientes 5,2 veces más rápido. En los prompts largos del modelo grande PyTorch gana por
  3,4 a 3,8, y en el paso de 16 secuencias con poco contexto, por el doble.
- **En el decode de una secuencia ya no queda casi nada que ganar:** con el modelo grande las capas lineales llegan al 93 % de lo que la
  memoria permite. En el de 16 secuencias y en el prefill llegan al 8 y al 11 %, y ahí es donde gana PyTorch.
- **Elegir mejor qué calcular puede valer más que una tarjeta.** El 20 de S6 es contra `tokenizers` como la llama el script del curso. Usada con sus
  hilos aprende los merges en 1,1 s, y la ventaja de la GPU es de 2,2 veces.
- **No todo conviene en la GPU.** Codificar un prompt o elegir un solo token es más rápido en la CPU.

La máquina de referencia del proyecto es esta RTX 3060 Ti y no la T4 de Colab que propone el enunciado. El
capítulo 9 dice qué cambia con eso.
