#pragma once

// El modelo en la GPU: el mismo calculo que CpuEngine con los kernels de
// gpu_kernels.h. Los pesos y todos los resultados intermedios viven en la GPU;
// por prompt solo suben los tokens y bajan los logits.
//
// Esta cabecera no usa CUDA: la puede incluir cualquier .cpp.

#include <cstddef>
#include <memory>
#include <vector>

#include "src/engine/sampling.h"
#include "src/engine/sequence.h"
#include "src/engine/weights.h"

namespace engine {

// Cuanto tardo una operacion dentro de una pasada del modelo.
struct OpTime {
  const char* op;
  double us;
};

// Lo que una secuencia guarda en la GPU entre un paso y el siguiente: por capa,
// las claves y los valores de sus posiciones y las ultimas entradas de la
// convolucion. La crea GpuEngine::new_cache.
class GpuCache {
 public:
  GpuCache(GpuCache&&) noexcept;
  GpuCache& operator=(GpuCache&&) noexcept;
  ~GpuCache();

  // Cuantas posiciones lleva la secuencia.
  int pos() const;

  // Vuelve a una posicion anterior; lo que venga despues pisa lo que habia. Con
  // 0 la secuencia empieza de nuevo. Con otra posicion las claves y los valores
  // son los de entonces, pero el historial de la convolucion no: sirve para
  // medir varias veces el mismo paso, no para generar.
  void rewind(int pos);

  // Cuantos bytes ocupa el de una secuencia.
  static std::size_t bytes(const Config& config);

 private:
  friend class GpuEngine;
  struct Impl;
  explicit GpuCache(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// Que operaciones usan su version optimizada (gpu_opt_kernels.h) y cuales la
// primera (gpu_kernels.h). Los resultados son los mismos salvo redondeo. Se
// eligen por separado para medir cuanto aporta cada una.
struct GpuKernels {
  bool linear = true;
  bool layer_norm = true;
  bool attention = true;
  // Menos lanzamientos: las sumas residuales y la GELU las hace el mismo kernel
  // que calcula lo que se suma. Las capas lineales, solo si `linear`.
  bool fused = true;

  // Todas en su primera version.
  static GpuKernels naive() {
    return {false, false, false, false};
  }

  // Si las cuentas de una posicion son las mismas, en el mismo orden, sin
  // importar cuantas entren juntas. Es asi en la primera version; las
  // optimizadas eligen otro kernel, o reparten la suma de otra forma, segun el
  // tamano.
  bool same_bits() const {
    return !linear && !layer_norm && !attention && !fused;
  }
};

// Una secuencia dentro de un paso de decode de varias.
struct BatchEntry {
  GpuCache* cache;
  Token token;  // el ultimo que se eligio, que todavia no entro
  Sampling sampling;
  float u;  // el numero al azar con que se elige el proximo
};

// Usa siempre la misma memoria de trabajo, asi que solo lo puede llamar un
// hilo a la vez: el dueno de la GPU.
class GpuEngine {
 public:
  // Copia los pesos a la GPU y reserva lugar para una secuencia tan larga como
  // el contexto. `weights` puede destruirse despues.
  explicit GpuEngine(const Weights& weights, GpuKernels kernels = {});
  ~GpuEngine();
  GpuEngine(const GpuEngine&) = delete;
  GpuEngine& operator=(const GpuEngine&) = delete;

  const Config& config() const;

  // Una secuencia vacia, con lugar para todo el contexto.
  GpuCache new_cache() const;

  // Las funciones que siguen hacen lo mismo que las de CpuEngine y lanzan lo
  // que check_sequence.

  // Los logits de todas las posiciones, [count x vocab_size], sin guardar nada.
  std::vector<float> forward(const Token* tokens, int count);

  // Procesa `count` tokens a continuacion de lo que ya hay en `cache` y
  // devuelve los logits de la ultima posicion, [vocab_size].
  std::vector<float> prefill(const Token* tokens, int count, GpuCache& cache);

  // Agrega un token a la secuencia y devuelve los logits de su posicion.
  std::vector<float> decode_step(Token token, GpuCache& cache);

  // Como `prefill`, pero elige el proximo token en la GPU y devuelve solo eso.
  Token prefill_and_choose(
      const Token* tokens, int count, GpuCache& cache, const Sampling& sampling, float u);

  // Un paso de decode para varias secuencias a la vez, cada una en su posicion:
  // agrega a cada una su token y devuelve el proximo que elige. Da lo mismo que
  // hacerlas de a una, salvo redondeo. Usa siempre los kernels optimizados.
  // Lanza std::invalid_argument si no hay ninguna, si son mas que max_batch() o
  // si dos usan el mismo cache, y lo que check_sequence si un token no es
  // valido o una secuencia esta llena. Con `logits` deja ahi los de cada una,
  // [entradas x vocab_size].
  std::vector<Token> decode_batch(const std::vector<BatchEntry>& entries,
                                  std::vector<float>* logits = nullptr);

  // Cuantas secuencias entran en un paso.
  int max_batch() const;

  // Continua el prompt eligiendo cada vez el token mas probable.
  std::vector<Token> generate_greedy(const Token* tokens, int count, int max_new);

  // Hace lo mismo que `prefill` y devuelve cuanto tardo cada una de sus
  // operaciones, en el orden en que corrieron, incluidas las copias de entrada
  // y de salida. La suma es la pasada entera: lo que la GPU espera entre una
  // operacion y la siguiente cuenta en la siguiente.
  std::vector<OpTime> profile(const Token* tokens, int count, GpuCache& cache);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}
