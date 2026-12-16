# Los datos y el modelo

## El corpus

Es el archivo de validación de TinyStories V2: 27 630 cuentos cortos en inglés, 22,1 MB, con licencia abierta
CDLA-Sharing-1.0. Se eligió porque un modelo de 5 millones de parámetros puede aprender a escribir cuentos
sencillos, y entonces se nota a simple vista si el motor funciona. Un script lo descarga de una revisión fija y
comprueba su SHA-256.

Con 768 merges, el corpus pasa de 22,1 millones de bytes a 6,5 millones de tokens: 3,40 bytes por token. Los
primeros merges son `"e "`, `"d "` y `"th"`; los últimos, `", and the "` o `"don't "`. Los últimos cuentos, que
suman el 10 % de los tokens, quedaron aparte para validar.

## El entrenamiento

Se entrenó con el código de referencia del curso, en la RTX 3060 Ti. La pregunta fue cuánto entrenar:

| Variante | Pasos | Tiempo | Pérdida de entrenamiento | Pérdida de validación |
|---|---:|---:|---:|---:|
| Presupuesto por defecto, tres semillas | 3 000 | 3,3 a 3,5 min | 1,756 a 1,760 | 1,940 a 1,948 |
| **Elegido** | 6 000 | 6,9 min | 1,478 | **1,843** |
| El doble | 12 000 | 14 min | 1,223 | 1,902 |
| Por defecto, en FP16 | 3 000 | 1,8 min | 1,759 | 1,942 |

![Pérdida de entrenamiento y de validación del modelo elegido, entrenado con 6000 pasos](../results/rtx3060ti/training/mid_s1337.png)

**Entrenar más no es mejor.** Con 12 000 pasos la pérdida de validación baja hasta el paso 6 750 y después sube, mientras
la de entrenamiento sigue bajando. El modelo tiene casi un parámetro por token de entrenamiento y empieza a
memorizar:

![Pérdida de entrenamiento y de validación con 12 000 pasos: la de validación toca fondo y vuelve a subir](../results/rtx3060ti/training/long_s1337.png)

La diferencia entre el modelo elegido y el de por defecto, 0,10, es diez veces la variación entre semillas. FP16
entrena 1,84 veces más rápido con la misma pérdida.

## Qué escribe

Con el prompt «Once upon a time», eligiendo siempre el token más probable:

> Once upon a time, a little girl named Sue found the perfect box under her bed. She was very happy and wanted to
> show her mom. Sue opened the box and found a pretty doll.

Las frases salen bien formadas. Los cuentos se repiten o pierden el hilo, como se espera de un modelo de este
tamaño. Cuando cierra un cuento emite el fin de texto, y el servidor usa ese byte para terminar la respuesta.
