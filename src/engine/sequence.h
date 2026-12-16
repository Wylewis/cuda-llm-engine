#pragma once

// Los tokens de una secuencia y lo que todo motor exige de ellos.

#include <cstdint>

#include "src/engine/weights.h"

namespace engine {

using Token = std::uint16_t;

// Comprueba que `count` tokens se puedan agregar a una secuencia que ya tiene
// `first_pos`. Lanza std::invalid_argument si no hay tokens o alguno no esta en
// el vocabulario, y std::length_error si la secuencia no entra en el contexto.
void check_sequence(const Config& config, const Token* tokens, int count, int first_pos);

}
