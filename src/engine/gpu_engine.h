#pragma once

// El modelo en la GPU: el mismo calculo que CpuEngine con los kernels de
// gpu_kernels.h. Los pesos y todos los resultados intermedios viven en la GPU;
// por prompt solo suben los tokens y bajan los logits.
//
// Esta cabecera no usa CUDA: la puede incluir cualquier .cpp.

#include <memory>
#include <vector>

#include "src/engine/sequence.h"
#include "src/engine/weights.h"

namespace engine {

// Cuanto tardo una operacion dentro de una pasada del modelo.
struct OpTime {
  const char* op;
  double us;
};

// Usa siempre la misma memoria de trabajo, asi que solo lo puede llamar un
// hilo a la vez: el dueno de la GPU.
class GpuEngine {
 public:
  // Copia los pesos a la GPU y reserva lugar para una secuencia tan larga como
  // el contexto. `weights` puede destruirse despues.
  explicit GpuEngine(const Weights& weights);
  ~GpuEngine();
  GpuEngine(const GpuEngine&) = delete;
  GpuEngine& operator=(const GpuEngine&) = delete;

  const Config& config() const;

  // Las tres funciones que siguen lanzan lo que check_sequence.

  // Los logits de todas las posiciones, [count x vocab_size].
  std::vector<float> forward(const Token* tokens, int count);

  // Procesa el prompt entero, desde la posicion 0, y devuelve los logits de la
  // ultima, [vocab_size]. Las claves y los valores de cada capa quedan
  // guardados en la GPU.
  std::vector<float> prefill(const Token* tokens, int count);

  // Hace un prefill y devuelve cuanto tardo cada una de sus operaciones, en el
  // orden en que corrieron, incluidas las copias de entrada y de salida. La
  // suma es el prefill entero: lo que la GPU espera entre una operacion y la
  // siguiente cuenta en la siguiente.
  std::vector<OpTime> profile_prefill(const Token* tokens, int count);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}
