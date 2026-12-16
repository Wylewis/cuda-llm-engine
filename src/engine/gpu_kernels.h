#pragma once

// Las operaciones del modelo en la GPU, en su primera version correcta. Cada
// una es la de cpu_kernels.h con los lazos de afuera convertidos en hilos de
// GPU: un hilo por salida, que hace solo su cuenta leyendo todo de la memoria
// global. Es el punto de partida contra el que se mide cada optimizacion.
//
// Todos los punteros apuntan a memoria de la GPU. Cada funcion lanza su kernel
// y vuelve sin esperarlo: el resultado esta listo despues de
// cudaDeviceSynchronize o de una copia al host. Que es cada argumento y que no
// puede solaparse esta en cpu_kernels.h; aqui solo se anota lo que cambia.
//
// Los indices dentro de los kernels son de 32 bits, que alcanzan de sobra para
// los tamanos del enunciado. Una operacion que necesite mas de 2^32 - 256
// hilos lanza std::length_error.

#include <cstddef>
#include <cstdint>

namespace engine::gpu {

// Un hilo por elemento de x.
void embed(const std::uint16_t* tokens,
           int first_pos,
           const float* tok_emb,
           const float* pos_emb,
           float* x,
           int rows,
           int width);

// Un hilo por fila: la media y la varianza son de la fila entera, y ese hilo
// la recorre tres veces, un valor tras otro.
void layer_norm(
    const float* x, const float* weight, const float* bias, float* y, int rows, int width);

// Un hilo por salida, que hace en orden los `in` productos de su fila de
// `weight`, de [out x in] como en cpu::linear. Sin bias si `bias` es nulo.
void linear(
    const float* x, const float* weight, const float* bias, float* y, int rows, int in, int out);

// Un hilo por valor. A diferencia de cpu::gelu, lee de `x` y escribe en `y`;
// `y` puede ser `x`, porque cada hilo lee y escribe solo su valor.
void gelu(const float* x, float* y, std::size_t count);

// y += x, un hilo por valor.
void add(float* y, const float* x, std::size_t count);

// Un hilo por salida, con sus `width` productos.
void causal_conv(const float* x,
                 const float* history,
                 const float* weight,
                 const float* bias,
                 float* y,
                 int rows,
                 int channels,
                 int width);

}
