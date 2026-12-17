# Limitaciones y qué sigue

## Lo que falta del enunciado

| Qué | Por qué no está |
|---|---|
| Las mediciones en la T4 y el cuaderno de Colab | Se decidió hacer todo en una sola máquina, con una RTX 3060 Ti. PyTorch y el motor se comparan ahí, en iguales condiciones |
| Las líneas de tiempo de Nsight y el roofline | Son lo que sigue |

## Límites de lo medido

- Es una sola tarjeta, bajo WSL 2, donde el controlador de Windows decide el reloj.
- El modelo entrenado es chico. Su capa lineal más grande tiene 262 144 pesos, y ahí la tarjeta no llega a ocuparse.
- El tiempo de espera de los clientes se midió dentro del mismo proceso, sin red.

## Lo que conviene hacer después

1. **Cuadrados más grandes en la capa lineal y en la atención,** donde está toda la diferencia con PyTorch.
1. **Juntar los prefill** de las peticiones que entran en la misma vuelta: son el 40 % del tiempo con 64 clientes.
2. **No reescribir los tramos del texto** que un merge no cambia: reescribir es el 81 % del entrenamiento del tokenizador.
3. **No dejar que la tarjeta baje el reloj** entre peticiones, o medir cuánto le cuesta a la primera que llega.
