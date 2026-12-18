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

Eligiendo al azar cambia el cuento y no la calidad. Con temperatura 0,8 y top-p 0,9, que es lo que usa la demo, y el prompt «The little
dog was sad because»:

> The little dog was sad becaused. It wanted to make the dog feel better. So, the dog was happy to help the dog. The dog wagged its
> tail and barked. The cat and the dog became good friends. They played and sang together all day long.

Con temperatura 1 y top-k 40, a partir de «Tom and Lily went to the park. They saw a»:

> Tom and Lily went to the park. They saw another boy named Tom and Lily. Tom said, "I like my hats!" They waved the dog's hat very
> much. Spot was sad. He wanted Lily to find a new friend like Lily.

Con temperatura 1,5 y sin recortar, las palabras dejan de serlo: «Ben and Sue en home unfil on a puke. Instead, they waited nicel to
the umquie's friend». Top-k y top-p existen para eso.

## Un prompt que termina en punto

«Once upon a time, there was a little girl named Lily.» recibe una respuesta vacía. Con un espacio después del punto, el mismo prompt
sigue el cuento. No es un error del motor. En el corpus, al punto casi siempre le sigue un espacio, y el tokenizador los junta en un solo
token. El punto suelto aparece 27 017 veces, y en el 95,8 % le sigue el fin del texto: el modelo aprendió que un punto sin espacio cierra el
cuento. Se encontró al graficar la espera de cada petición del servidor, donde una de cada siete terminaba enseguida (entrada 28).
