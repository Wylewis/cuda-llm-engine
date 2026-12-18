# Guion de la demo

Tres minutos: el servidor contesta a varios clientes a la vez y escribe sus métricas mientras lo hace. Son tres escenas, y entre una y otra
el programa espera un Enter, para poder hablar sin apuro.

## Antes de grabar

1. Cerrar lo que use la tarjeta: juegos y cualquier otro programa que genere con ella. Si algo más la ocupa, los números bajan.
2. Compilar, una sola vez: `demo.cmd preparar`. Tarda unos minutos.
3. Abrir una terminal grande, con letra de 16 puntos o más, y ensayar una vez: `demo.cmd`.
4. Para grabar en Windows alcanza con la barra de juegos: `Win + Alt + R` empieza y termina la grabación de la ventana activa.

## Las tres escenas

| | Qué se ve | Qué decir | Tiempo |
|---|---|---|---|
| Inicio | El nombre de la tarjeta | Qué es: un motor de inferencia y un servidor escritos desde cero en C++ y CUDA, sin bibliotecas. El modelo tiene 5 millones de parámetros y escribe cuentos cortos en inglés | 20 s |
| 1 | 16 clientes, 16 lugares | Un solo hilo es dueño de la GPU. En cada paso genera un token para todas las peticiones activas. Las líneas que pasan son las métricas en vivo: cuántas hay activas y cuántos tokens por segundo salen. Abajo, dos de las respuestas | 50 s |
| 2 | Los mismos clientes, un solo lugar | Sin lote se atienden de a una. Salen once veces menos tokens por segundo, y casi toda la espera de cada cliente es cola | 40 s |
| 3 | Lo mismo que la primera, en la CPU | El mismo servidor con el motor de CPU detrás: 25 veces menos. La tarjeta, con el lote, es lo que hace la diferencia | 40 s |
| Cierre | La última línea | El motor da los mismos tokens que PyTorch con los mismos pesos, en la CPU y en la GPU, y eso se comprueba en las pruebas. El reporte explica cada número | 20 s |

## Los números que deberían salir

Medidos en la RTX 3060 Ti con este mismo programa:

| Escena | Qué corre | Dura | Tokens por segundo |
|---|---|---:|---:|
| 1 | 640 peticiones de 16 clientes, 16 lugares, GPU | 4,7 s | 15 900 |
| 2 | 80 peticiones de 16 clientes, 1 lugar, GPU | 6,7 s | 1 420 |
| 3 | 32 peticiones de 16 clientes, 16 lugares, CPU | 5,8 s | 640 |

Las métricas en vivo salen cada medio segundo. En la escena 1 muestran entre 15 000 y 16 500 tokens por segundo, con 15 o 16 peticiones activas.

Cada cliente manda todas sus peticiones de entrada, así que la mayoría espera en la cola: por eso el resumen de la escena 1 dice que la mitad recibió su primer token
antes de 2,2 s. Es la cola y no el modelo, que tarda menos de 2 ms en darlo.

Si en la escena 1 salen muchos menos, algo más está usando la tarjeta.

## Sin Docker

```
./tools/demo.sh                  con build-cuda
BUILD=build ./tools/demo.sh      sin GPU, sobre la emulación: muestra que funciona, pero es lenta
```
