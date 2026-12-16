#pragma once

// Los kernels de un paso de decode con varias secuencias a la vez. Cada fila es
// una secuencia distinta, con su posicion y su propio KV cache en otro lugar de
// la memoria. Son las operaciones que miran el cache; las demas (LayerNorm,
// capas lineales) no distinguen de donde viene cada fila y son las de siempre.

#include <cstddef>

#include "src/engine/gpu_sampling.h"
#include "src/engine/sequence.h"

namespace engine::gpu::batch {

// Donde esta cada cosa dentro del cache de una secuencia: capa tras capa, las
// claves, los valores, ambos de [n_heads][context][head_dim], y el historial de
// la convolucion.
struct CacheLayout {
  std::size_t kv_size;
  std::size_t layer_size;
};

// Una secuencia en un paso. El arreglo se arma en el host y sube una vez.
struct Row {
  float* cache;  // el principio de su cache, en la GPU
  int pos;       // la posicion del token que entra
  Token token;
};

// x[r] = tok_emb[token] + pos_emb[pos], un hilo por elemento.
void embed(
    const Row* rows, const float* tok_emb, const float* pos_emb, float* x, int count, int width);

// Suma a `y` la convolucion de cada fila con el historial de su secuencia y
// corre ese historial. Un hilo por fila y canal hace las dos cosas.
void causal_conv_add(const Row* rows,
                     CacheLayout layout,
                     int layer,
                     const float* x,
                     const float* weight,
                     const float* bias,
                     float* y,
                     int count,
                     int channels,
                     int width);

// Guarda la clave y el valor de cada fila en el cache de su secuencia.
void store_keys_values(const Row* rows,
                       CacheLayout layout,
                       int layer,
                       const float* qkv,
                       int count,
                       int n_heads,
                       int head_dim,
                       int capacity);

// Cada fila atiende a las claves de su secuencia. Un bloque por fila y cabeza,
// como opt::attention_split.
void attention(const Row* rows,
               CacheLayout layout,
               int layer,
               const float* queries,
               int query_stride,
               float* out,
               int count,
               int n_heads,
               int head_dim,
               int capacity,
               int window);

}
