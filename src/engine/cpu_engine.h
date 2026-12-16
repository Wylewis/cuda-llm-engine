#pragma once

// El modelo en la CPU: el forward completo, y el mismo calculo por partes con
// un KV cache (prefill del prompt y un paso de decode por token nuevo). Sigue a
// third_party/reference/model.py y tiene que dar sus mismas salidas. Corre en
// un hilo o reparte cada operacion entre varios.

#include <cstddef>
#include <memory>
#include <vector>

#include "src/engine/sequence.h"
#include "src/engine/thread_pool.h"
#include "src/engine/weights.h"

namespace engine {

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

// Cuando reparte el motor una operacion entre sus hilos.
enum class Split {
  // Solo cuando a cada hilo le toca mas trabajo que lo que cuesta despertarlo.
  WhenWorthIt,
  // Siempre que haya algo que repartir. Sirve para medir cuanto cuesta
  // repartir un trabajo demasiado chico.
  Always,
};

class CpuEngine {
 public:
  // No copia los pesos: `weights` tiene que vivir mas que el motor.
  // Con `threads` mayor que 1 el motor crea ese numero de hilos, contando al
  // que lo llama, y da exactamente los mismos resultados que con uno. Lanza
  // std::invalid_argument si threads < 1, o si es mayor que 1 y `linear` no es
  // LinearKernel::Fast, la unica forma que se reparte.
  explicit CpuEngine(const Weights& weights,
                     LinearKernel linear = LinearKernel::Reference,
                     int threads = 1,
                     Split split = Split::WhenWorthIt);

  const Config& config() const {
    return weights_.config();
  }

  int threads() const {
    return pool_ != nullptr ? pool_->threads() : 1;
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

  // Las otras operaciones que se reparten cuando hay mas de un hilo.
  void layer_norm(
      const float* x, const float* weight, const float* bias, float* y, int rows, int width) const;
  void attention(const float* qkv,
                 const float* keys,
                 const float* values,
                 float* out,
                 int rows,
                 int first_pos) const;
  void gelu(float* x, std::size_t count) const;

  const Weights& weights_;
  LinearKernel linear_;
  Split split_;
  std::vector<Transposed> transposed_;
  std::vector<float> tok_emb_transposed_;
  // Nulo con un solo hilo.
  std::unique_ptr<ThreadPool> pool_;
};

}
