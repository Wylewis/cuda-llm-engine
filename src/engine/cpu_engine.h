#pragma once

// El modelo en un hilo de CPU: el forward completo, y el mismo calculo por
// partes con un KV cache (prefill del prompt y un paso de decode por token
// nuevo). Sigue a third_party/reference/model.py y tiene que dar sus mismas
// salidas.

#include <cstdint>
#include <vector>

#include "src/engine/weights.h"

namespace engine {

using Token = std::uint16_t;

// Lo que una secuencia guarda entre un paso y el siguiente.
struct Cache {
  // El KV cache: por capa, las claves y los valores de cada posicion ya
  // procesada, por cabeza: [n_heads][context][head_dim].
  std::vector<std::vector<float>> keys;
  std::vector<std::vector<float>> values;
  // Por capa, las ultimas conv_width - 1 entradas de la convolucion.
  std::vector<std::vector<float>> conv_history;
  // Cuantas posiciones lleva la secuencia.
  int pos = 0;
};

// Con que operacion hace el motor sus capas lineales. Las dos dan exactamente
// los mismos resultados.
enum class LinearKernel {
  // cpu::linear, la forma directa: es la referencia.
  Reference,
  // cpu::linear_axpy_blocked, la mas rapida en un hilo. Guarda ademas una
  // copia traspuesta de cada matriz.
  Fast,
};

class CpuEngine {
 public:
  // No copia los pesos: `weights` tiene que vivir mas que el motor.
  explicit CpuEngine(const Weights& weights, LinearKernel linear = LinearKernel::Reference);

  const Config& config() const {
    return weights_.config();
  }

  // Una secuencia vacia.
  Cache new_cache() const;

  // Las funciones que siguen lanzan std::invalid_argument si un token no esta
  // en el vocabulario o no hay tokens, y std::length_error si la secuencia no
  // entra en el contexto.

  // Los logits de todas las posiciones, [count x vocab_size], sin guardar nada.
  std::vector<float> forward(const Token* tokens, int count) const;

  // Procesa `count` tokens a continuacion de lo que ya hay en `cache` y
  // devuelve los logits de la ultima posicion, [vocab_size].
  std::vector<float> prefill(const Token* tokens, int count, Cache& cache) const;

  // Agrega un token a la secuencia y devuelve los logits de su posicion.
  std::vector<float> decode_step(Token token, Cache& cache) const;

  // Continua el prompt eligiendo cada vez el token mas probable. Genera hasta
  // `max_new` tokens y se detiene antes si el contexto se llena, como
  // generate_greedy en la referencia.
  std::vector<Token> generate_greedy(const Token* tokens, int count, int max_new) const;

 private:
  // Las matrices de una capa, traspuestas, para LinearKernel::Fast.
  struct Transposed {
    std::vector<float> qkv;
    std::vector<float> proj;
    std::vector<float> fc1;
    std::vector<float> fc2;
  };

  std::vector<float> run(const Token* tokens, int count, Cache& cache, bool all_logits) const;

  // y = x W^T + bias con la operacion elegida. `weight` es la matriz como
  // esta en los pesos y `transposed`, su copia traspuesta.
  void linear(const float* x,
              const float* weight,
              const std::vector<float>& transposed,
              const float* bias,
              float* y,
              int rows,
              int in,
              int out) const;

  const Weights& weights_;
  LinearKernel linear_;
  std::vector<Transposed> transposed_;
  std::vector<float> tok_emb_transposed_;
};

}
