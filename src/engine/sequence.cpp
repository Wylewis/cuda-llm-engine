#include "src/engine/sequence.h"

#include <stdexcept>
#include <string>

namespace engine {

void check_sequence(const Config& config, const Token* tokens, int count, int first_pos) {
  if (count <= 0) {
    throw std::invalid_argument("hace falta al menos un token");
  }
  if (first_pos + count > config.context) {
    throw std::length_error("la secuencia tendria " + std::to_string(first_pos + count) +
                            " tokens y el contexto es de " + std::to_string(config.context));
  }
  for (int i = 0; i < count; ++i) {
    if (tokens[i] >= config.vocab_size) {
      throw std::invalid_argument("el token " + std::to_string(tokens[i]) +
                                  " no esta en el vocabulario de " +
                                  std::to_string(config.vocab_size));
    }
  }
}

}
