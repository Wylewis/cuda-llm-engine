# Qué salió mal y qué salió bien

## Los problemas

| Síntoma | Cómo se encontró | Causa | Arreglo |
|---|---|---|---|
| El mismo kernel de CPU medía hasta 57 % más lento según el programa | Se midió en dos ejecutables | Dónde quedaba su lazo en el ejecutable | `-falign-loops=64`, fijo para todo |
| La forma rápida de la capa lineal daba otros bits en la Mac | Una prueba que exige igualdad exacta | El compilador fundía multiplicación y suma en un lazo y en el otro no | `-ffp-contract=off` |
| El mismo kernel de GPU tardaba hasta 9,5 veces más, con poca dispersión | Se repitió tras 2 s de reposo mirando el reloj | La tarjeta baja a 210 MHz cuando descansa y tarda en volver | Medio segundo de trabajo antes de medir y corridas de 20 ms |
| Con 12 capas el prefill tardaba 2,6 veces lo que con 6 | Se midió el mismo modelo antes y después de calentar la tarjeta, mirando el reloj | A 90 °C la tarjeta bajó de 1 965 a 1 410 MHz | Esperar a que se enfríe. Se repitieron 220 casos anteriores: solo cambió la capa más grande, un 16 % |
| Dos hilos eran más lentos que uno en una capa | Se separaron las salidas de cada hilo | Falso compartido: los dos escribían en la misma línea de caché | Repartir por filas |
| Un prefill de 16 tokens salió más lento que antes de optimizar | La medición del motor entero | El límite para elegir el kernel miraba las filas y no las salidas | Regla por cantidad de salidas. Pasó otra vez con la atención |
| La emulación compilaba código que `nvcc` rechazaba | Al compilar en la PC | `warpSize` no es una constante en CUDA 12.1 | Una constante propia |
| Un paso de decode midió 1,6 veces más | Las dos corridas no coincidían | Otro programa empezó a usar la tarjeta | El script mira la tarjeta antes y después, y repite |
| El servidor rendía menos de lo calculado con 64 clientes | El lote medio era de 35 lugares de 64 | Pocas peticiones por cliente: se medía el lote vaciándose | Una lista común y cuatro veces más peticiones |
| Un benchmark tardaba diez minutos en vez de segundos | Se miró qué hacía mientras corría | Dividía el tiempo antes de decidir cuántas repeticiones hacer | Dividir al final |
| Nsight Systems terminaba bien pero no grababa ningún kernel | Cinco combinaciones de opciones sobre un programa mínimo; después, la biblioteca que usa por debajo, que sí los veía | En WSL2 no logra pasar las marcas de tiempo de la tarjeta al reloj de la CPU, y descarta los datos | El ajuste que documenta NVIDIA, que el script pone solo |
| El techo de cálculo del roofline dio menos que lo nominal | Con la tarjeta por encima del reloj nominal no podía ser | El kernel de prueba gastaba instrucciones en contar las vueltas del lazo | 16 pasos por vuelta: 17 608 GFLOP/s en vez de 15 334 |
| Una de cada siete peticiones volvía vacía | La curva de latencias tenía un escalón que los percentiles no mostraban | Su prompt terminaba en punto. En el corpus, a un punto sin espacio le sigue el fin del texto el 95,8 % de las veces | No es un error: se explica y se evita en la demo |
| El servidor podía perder un lugar si fallaba un paso | Un error puesto a propósito que ninguna prueba vio | La prueba hacía fallar un solo paso y quedaba otro lugar | Fallan más pasos que lugares |
| Algunos errores a propósito parecían detectados y no lo estaban | Una prueba siguió fallando con el código ya sano | `make` compara las fechas por segundos y no recompilaba | Esperar más de un segundo entre cambios |

## Lo que no se resolvió

- **La PC comete errores al azar.** Una prueba falló una vez y pasó las 19 siguientes; el compilador se cayó una vez; 3 de
  336 figuras salieron con 4 u 8 píxeles cambiados. Los píxeles muestran un patrón, siempre el mismo byte de cada 8 a lo
  largo de una línea de caché, y Windows tuvo varios pantallazos azules. Después de un reinicio se probaron casi 19 GB de
  memoria a la vez, los 16 procesadores y otras 940 figuras, y no apareció ningún error. La causa sigue sin conocerse. Mientras tanto, lo que falla se repite y se informa, y cada benchmark compara sus resultados con los de la
  CPU en la misma corrida.
- **Una capa tarda 3,5 % más que la suma de sus operaciones** aunque el modelo entre entero en la caché (entrada 8).
- **Unos 48 ms del prefill en un hilo no están en ninguna operación medida.** Con hilos se reparten, así que están dentro
  de ellas (entradas 9 y 10).
- **Aprender los merges en un hilo pasó de 20,5 a 23,9 s** entre dos mediciones separadas por una semana. Cambiaron las
  opciones del compilador; no se comprobó que sea eso.

## Lo que salió bien

- **Escribir lo esperado antes de medir.** Obligó a hacer la cuenta, y cada diferencia grande terminó en algo aprendido.
- **Empezar por una versión de CPU simple y correcta.** Todo lo demás se comparó contra ella.
- **Guardar todas las versiones de cada kernel.** Permite medir en la misma corrida qué aporta cada paso.
- **La emulación del curso.** Con ella se escribió y se probó casi todo el código de GPU sin una GPU, con ThreadSanitizer.
- **Dos corridas completas de cada medición.** Así se notó la contaminada, que por dentro parecía normal.
- **Una parte por pull request,** con sus pruebas, su medición y su entrada en el registro.
