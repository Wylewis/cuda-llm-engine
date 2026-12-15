#pragma once

// Las operaciones de cpu_kernels.h que mas tiempo llevan, repartidas entre los
// hilos de un pool. Cada salida la calcula un solo hilo, con las mismas sumas
// y en el mismo orden que en un hilo: el resultado es identico.
//
// Cada funcion recibe un `grain`: lo minimo que le toca a cada hilo. Si el
// trabajo no llega a dos granos, lo hace entero el hilo que llama.

#include <cstddef>

#include "src/engine/thread_pool.h"

namespace engine::cpu_mt {

// cpu::linear_axpy_blocked dando a cada hilo un grupo de filas; `grain` va en
// filas y conviene que sea multiplo de 4, que es de a cuantas filas trabaja.
// Cada hilo recorre la matriz entera.
void linear_by_rows(ThreadPool& pool,
                    const float* x,
                    const float* weight_t,
                    const float* bias,
                    float* y,
                    int rows,
                    int in,
                    int out,
                    int grain);

// Lo mismo dando a cada hilo un grupo de salidas; `grain` va en salidas. Cada
// hilo recorre solo su franja de la matriz, y sirve tambien con una sola fila.
void linear_by_outputs(ThreadPool& pool,
                       const float* x,
                       const float* weight_t,
                       const float* bias,
                       float* y,
                       int rows,
                       int in,
                       int out,
                       int grain);

// cpu::attention; `grain` va en pares de fila y cabeza.
void attention(ThreadPool& pool,
               const float* queries,
               int query_stride,
               const float* keys,
               const float* values,
               float* out,
               int rows,
               int first_pos,
               int n_heads,
               int head_dim,
               int capacity,
               int window,
               int grain);

// cpu::gelu; `grain` va en valores.
void gelu(ThreadPool& pool, float* x, std::size_t count, int grain);

// cpu::layer_norm; `grain` va en filas.
void layer_norm(ThreadPool& pool,
                const float* x,
                const float* weight,
                const float* bias,
                float* y,
                int rows,
                int width,
                int grain);

}
