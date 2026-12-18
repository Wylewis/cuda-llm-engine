#pragma once

// Lo que el servidor necesita del modelo. El servidor reparte lugares: cada
// peticion activa ocupa uno, con su KV cache, y lo libera al terminar.

#include <functional>
#include <memory>
#include <vector>

#include "src/engine/sampling.h"
#include "src/engine/sequence.h"
#include "src/engine/weights.h"

namespace server {

using engine::Sampling;
using engine::Token;

// Una peticion activa en un paso de decode.
struct Step {
  int slot;
  Token token;  // el ultimo que se eligio, que todavia no entro
  Sampling sampling;
  float u;  // el numero al azar con que se elige el proximo
};

// Todas sus funciones las llama un solo hilo, el mismo que la crea: si el
// modelo esta en la GPU, ese hilo es su unico dueno.
class Backend {
 public:
  virtual ~Backend() = default;

  // Cuantas posiciones entran en una secuencia.
  virtual int context() const = 0;

  // Procesa un prompt en un lugar libre, o que otra peticion dejo, y devuelve
  // el primer token de la respuesta.
  virtual Token start(int slot,
                      const std::vector<Token>& prompt,
                      const Sampling& sampling,
                      float u) = 0;

  // Agrega un token a cada peticion y devuelve el proximo de cada una.
  virtual std::vector<Token> step(const std::vector<Step>& steps) = 0;
};

// Crea el modelo con `slots` lugares. La llama el hilo del servidor.
using BackendFactory = std::function<std::unique_ptr<Backend>(int slots)>;

// El motor de CPU: hace cada peticion del paso por su cuenta, una tras otra.
// Con mas de un hilo reparte cada operacion cuando conviene, que es en los prompts.
BackendFactory cpu_backend(const engine::Weights& weights, int threads = 1);

// El motor de GPU: hace todas las de un paso a la vez. Esta en gpu_backend.cpp.
// Los pesos tienen que vivir hasta que el servidor arranque.
BackendFactory gpu_backend(const engine::Weights& weights);

}
