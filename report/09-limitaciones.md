# Limitaciones y qué sigue

## Lo que falta del enunciado

| Qué | Por qué no está |
|---|---|
| Las mediciones en la T4 y el cuaderno de Colab | Falta una sesión de Colab |
| Los tiempos de PyTorch y la tabla de escenarios S1 a S7 | Falta correr `bench_torch.py`, en las dos máquinas |
| Los modelos grandes, hasta `d_model` 1 024, 12 capas y 2 048 posiciones | El motor los acepta, pero falta generarlos, compararlos y medirlos |
| La comparación con `tokenizers` de Hugging Face | No llegó a correrse en la PC |
| Las líneas de tiempo de Nsight y el roofline | Necesitan los puntos anteriores |

## Límites de lo medido

- Es una sola tarjeta, bajo WSL 2, donde el controlador de Windows decide el reloj.
- El modelo es chico. Su capa lineal más grande tiene 262 144 pesos, y ahí la tarjeta no llega a ocuparse.
- El tiempo de espera de los clientes se midió dentro del mismo proceso, sin red.

## Lo que conviene hacer después

1. **Juntar los prefill** de las peticiones que entran en la misma vuelta: son el 40 % del tiempo con 64 clientes.
2. **No reescribir los tramos del texto** que un merge no cambia: reescribir es el 81 % del entrenamiento del tokenizador.
3. **No dejar que la tarjeta baje el reloj** entre peticiones, o medir cuánto le cuesta a la primera que llega.
