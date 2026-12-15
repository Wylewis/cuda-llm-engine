#pragma once

// El modelo y los tokens sobre los que corren los benchmarks del motor.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "bench/harness.h"
#include "src/engine/cpu_engine.h"
#include "src/engine/weights.h"

namespace bench {

// El modelo entrenado de `directory`. Con --quick, uno minimo con pesos al
// azar, para que el benchmark corra en segundos y sin depender de un archivo.
inline engine::Weights load_model(const Options& options, const std::string& directory) {
  if (options.quick) {
    engine::Config config;
    config.vocab_size = 64;
    config.d_model = 32;
    config.n_layers = 2;
    config.n_heads = 2;
    config.context = 32;
    config.conv_width = 4;
    config.window = 0;
    return engine::random_weights(config, 2026);
  }
  try {
    return engine::Weights::load(directory + "/weights.bin");
  } catch (const std::runtime_error& error) {
    std::fprintf(stderr, "%s\nel benchmark se corre desde la raiz del repositorio\n", error.what());
    std::exit(1);
  }
}

// Tokens cualesquiera del vocabulario, siempre los mismos. El tiempo del motor
// no depende de cuales sean.
inline std::vector<engine::Token> sample_tokens(int count, int vocab_size, std::uint32_t seed) {
  std::vector<engine::Token> tokens(static_cast<std::size_t>(count));
  std::uint32_t state = seed;
  for (engine::Token& token : tokens) {
    state = state * 1664525u + 1013904223u;
    token = static_cast<engine::Token>((state >> 16) % static_cast<std::uint32_t>(vocab_size));
  }
  return tokens;
}

inline void describe_model(const engine::Config& config) {
  std::printf("modelo     d_model %d, %d capas, %d cabezas, contexto %d, filtro %d, ventana %d\n",
              config.d_model,
              config.n_layers,
              config.n_heads,
              config.context,
              config.conv_width,
              config.window);
}

// Las dos versiones del motor en un hilo que se miden lado a lado.
struct EngineKind {
  const char* variant;
  engine::LinearKernel linear;
};

// cpu_seq es la forma directa, la referencia; cpu_opt, la misma con las capas
// lineales rapidas.
inline const EngineKind ENGINE_KINDS[] = {
    {"cpu_seq", engine::LinearKernel::Reference},
    {"cpu_opt", engine::LinearKernel::Fast},
};

// Con cuantos hilos se mide: 1, 2, 4... hasta los que tiene la maquina.
inline std::vector<int> thread_counts(const Options& options) {
  const int available = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  const int limit = options.quick ? std::min(available, 2) : available;
  std::vector<int> counts;
  for (int threads = 1; threads <= limit; threads *= 2) {
    counts.push_back(threads);
  }
  return counts;
}

// Deja la cache como al empezar una secuencia, sin volver a pedir memoria.
inline void reset(engine::Cache& cache) {
  cache.pos = 0;
  for (std::vector<float>& history : cache.conv_history) {
    std::fill(history.begin(), history.end(), 0.f);
  }
}

// Un paso de decode que se puede repetir desde la misma posicion: antes de
// cada paso la cache vuelve a tener los primeros `context` tokens.
class DecodeStep {
 public:
  DecodeStep(const engine::CpuEngine& engine, const std::vector<engine::Token>& tokens, int context)
      : engine_(engine), next_(tokens[static_cast<std::size_t>(context)]), context_(context) {
    cache_ = engine.new_cache();
    engine.prefill(tokens.data(), context, cache_);
    history_ = cache_.conv_history;
  }

  std::vector<float> run() {
    cache_.pos = context_;
    cache_.conv_history = history_;
    return engine_.decode_step(next_, cache_);
  }

 private:
  const engine::CpuEngine& engine_;
  engine::Cache cache_;
  std::vector<std::vector<float>> history_;
  engine::Token next_;
  int context_;
};

}
