#pragma once

// Como se elige el proximo token a partir de los logits. Esta cabecera y las
// funciones de CPU no usan CUDA; la version de GPU esta en gpu_sampling.h y
// elige el mismo token.

#include <cstdint>

#include "src/engine/sequence.h"

namespace engine {

// Se aplican en este orden: los logits se dividen por la temperatura, quedan
// los top_k mas probables y, de esos, los primeros hasta juntar top_p de su
// probabilidad. Entre los que quedan se elige al azar segun su probabilidad.
struct Sampling {
  float temperature = 0.f;  // 0: siempre el mas probable, sin azar
  int top_k = 0;            // 0: sin limite
  float top_p = 1.f;        // 1: sin limite
};

// Lanza std::invalid_argument si la temperatura es negativa o no es un numero
// finito, si top_k es negativo o si top_p no esta en (0, 1].
void check_sampling(const Sampling& sampling);

// Un numero en [0, 1) que depende solo de la semilla y de la posicion. No hay
// estado: cada peticion tiene su semilla y el token numero `index` sale siempre
// igual, sin importar que otras peticiones se atiendan a la vez ni si elige la
// CPU o la GPU.
float uniform(std::uint64_t seed, std::uint64_t index);

// El token que sale con el numero al azar `u`. Entre dos tokens con el mismo
// logit va primero el de menor indice. Ordena el vocabulario entero: es la
// forma directa, la referencia.
Token sample_sorted(const float* logits, int vocab_size, const Sampling& sampling, float u);

// Lo mismo sin ordenar todo: saca los mas probables de un monticulo, de a uno,
// hasta juntar los que hacen falta.
Token sample(const float* logits, int vocab_size, const Sampling& sampling, float u);

}
