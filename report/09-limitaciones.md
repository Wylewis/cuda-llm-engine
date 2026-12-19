# Limitaciones y qué sigue

## Diferencias con el enunciado

| El enunciado | Lo que se hizo |
|---|---|
| Propone desarrollar y medir en Colab, con una T4 | La máquina de referencia es una RTX 3060 Ti con un Ryzen 7 3700X. Todo se midió ahí, y PyTorch y el motor se comparan en iguales condiciones. Los números no son los de una T4, y la CPU tiene 16 hilos en lugar de los 2 de Colab |
| Pide un cuaderno de Colab que repita todo | El cuaderno repite todo desde un clon limpio. Se ejecutó entero en la máquina de referencia, dentro del contenedor del proyecto, y no en Colab |
| Sugiere Nsight Compute para los contadores | No puede perfilar una tarjeta a través de WSL 2. Los conteos se hacen a mano, como permite el enunciado |
| Pide el registro de experimentos completo dentro del PDF, y cada medición con su gráfico | El PDF tiene un máximo de 25 páginas. Lleva un renglón por experimento (capítulo 10) y las 23 figuras que nombra la sección 6.8. Las 31 entradas completas están en `docs/bitacora.md`, y las 58 figuras, en `results/rtx3060ti/` |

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
