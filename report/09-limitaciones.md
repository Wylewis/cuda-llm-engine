# Limitaciones y qué sigue

## Lo que falta del enunciado

| Qué | Por qué no está |
|---|---|
| Las mediciones en la T4 | Se decidió hacer todo en una sola máquina, con una RTX 3060 Ti. PyTorch y el motor se comparan ahí, en iguales condiciones |
| Correr el cuaderno en Colab | El cuaderno está y repite todo desde cero. Se probó entero dentro del contenedor del proyecto, en esta máquina, y no en Colab |
| Nsight Compute | No puede perfilar una tarjeta a través de WSL 2. Los conteos se hacen a mano, como permite el enunciado |

## Límites de lo medido

- Es una sola tarjeta, bajo WSL 2, donde el controlador de Windows decide el reloj.
- El modelo entrenado es chico. Su capa lineal más grande tiene 262 144 pesos, y ahí la tarjeta no llega a ocuparse.
- El tiempo de espera de los clientes se midió dentro del mismo proceso, sin red.
- Los tiempos de cada kernel dentro del motor son los de Nsight Systems, que en WSL 2 convierte las marcas de tiempo de la tarjeta con menos precisión.

## Lo que conviene hacer después

1. **Un kernel para pocas filas en la capa lineal.** Con el modelo grande y 16 secuencias PyTorch la hace 8 veces más rápido.
2. **Cuadrados más grandes en la capa lineal y en la atención,** donde está la diferencia con PyTorch en los prompts largos.
3. **Juntar los prefill** de las peticiones que entran en la misma vuelta: son el 40 % del tiempo con 64 clientes.
4. **No reescribir los tramos del texto** que un merge no cambia: reescribir es el 81 % del entrenamiento del tokenizador.
5. **No dejar que la tarjeta baje el reloj** entre peticiones, o medir cuánto le cuesta a la primera que llega.
6. **Aprender los merges sobre las palabras distintas,** como hace `tokenizers`: son 91 KB en lugar de 22 MB. Cambia el resultado, porque
   ningún merge cruzaría un espacio.
