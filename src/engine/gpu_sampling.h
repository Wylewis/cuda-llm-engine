#pragma once

// El sampling en la GPU: elige el proximo token de muchas filas de logits a la
// vez, sin bajarlas. Da el mismo token que engine::sample salvo que `u` caiga
// justo en el limite entre dos, a un redondeo de distancia.

#include "src/engine/sampling.h"

namespace engine::gpu {

// El vocabulario mas grande que admite: se ordena en la memoria compartida.
constexpr int MAX_SAMPLING_VOCAB = 1024;

// Lo que cambia de una fila a otra.
struct SampleRow {
  Sampling sampling;
  float u;
};

// Deja en tokens[r] el de la fila r de `logits`, de [rows x vocab_size]. Un
// bloque por fila. Todos los punteros son de la GPU. Lanza
// std::invalid_argument si el vocabulario pasa de MAX_SAMPLING_VOCAB.
void sample(const float* logits, const SampleRow* rows, Token* tokens, int count, int vocab_size);

}
