// El motor de GPU contra PyTorch, con los mismos reference.json y los mismos
// limites de error que el de CPU (tests/reference_test.cpp).
//
// Los tokens que genera el modelo se comprueban de dos maneras: en un solo
// forward sobre el prompt seguido de los tokens de PyTorch, que da en cada
// posicion el que el modelo elegiria, y generandolos de a uno con el KV cache.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "cuda_compat.h"
#include "expect.h"
#include "json.h"
#include "reference.h"
#include "src/engine/cpu_kernels.h"
#include "src/engine/gpu_engine.h"
#include "src/engine/weights.h"

namespace {

// La emulacion tarda segundos por cada secuencia larga del modelo entrenado:
// ahi se prueban solo las secuencias de hasta 40 tokens. Con nvcc, todas.
constexpr int MAX_TOKENS = BY_BACKEND(1 << 30, 40);

struct Totals {
  int entries = 0;
  int skipped = 0;
  int tokens = 0;
  int equal = 0;
  float absolute = 0.f;
  float relative = 0.f;
};

void check_entry(engine::GpuEngine& engine, const test::Json& entry, Totals& totals) {
  const std::vector<engine::Token> prompt = test::tokens_of(entry.at("prompt"));
  const std::vector<engine::Token> greedy = test::tokens_of(entry.at("greedy"));
  const test::Json& expected_logits = entry.at("last_logits");
  const int count = static_cast<int>(prompt.size());
  const int vocab_size = engine.config().vocab_size;
  if (count > MAX_TOKENS) {
    ++totals.skipped;
    return;
  }

  // El ultimo token generado no entra: nadie pregunta que viene despues.
  std::vector<engine::Token> sequence = prompt;
  sequence.insert(sequence.end(), greedy.begin(), greedy.end() - 1);
  sequence.resize(std::min(sequence.size(), static_cast<std::size_t>(MAX_TOKENS)));
  const int length = static_cast<int>(sequence.size());
  const std::vector<float> logits = engine.forward(sequence.data(), length);

  const float* last = logits.data() + static_cast<std::size_t>(count - 1) * vocab_size;
  EXPECT_TRUE(static_cast<int>(expected_logits.size()) == vocab_size);
  float worst = 0.f;
  float largest = 0.f;
  for (int i = 0; i < vocab_size; ++i) {
    const float expected =
        static_cast<float>(expected_logits.at(static_cast<std::size_t>(i)).number);
    const float error = std::fabs(last[i] - expected);
    EXPECT_TRUE(!std::isnan(error));
    worst = std::max(worst, error);
    largest = std::max(largest, std::fabs(expected));
  }
  EXPECT_TRUE(worst <= test::ABSOLUTE_TOLERANCE);
  EXPECT_TRUE(worst <= test::RELATIVE_TOLERANCE * largest);

  // El prefill del prompt solo, que es lo que usa el motor, da esos mismos
  // logits: las posiciones de despues no cambian las de antes.
  engine::GpuCache cache = engine.new_cache();
  const std::vector<float> prefill = engine.prefill(prompt.data(), count, cache);
  EXPECT_TRUE(std::equal(prefill.begin(), prefill.end(), last));

  const int compared = length - count + 1;
  int equal = 0;
  for (int i = 0; i < compared; ++i) {
    const float* row = logits.data() + static_cast<std::size_t>(count - 1 + i) * vocab_size;
    equal += engine::cpu::argmax(row, vocab_size) == greedy[static_cast<std::size_t>(i)] ? 1 : 0;
  }
  EXPECT_TRUE(equal == compared);
  const std::vector<engine::Token> generated =
      engine.generate_greedy(prompt.data(), count, compared);
  EXPECT_TRUE(generated == std::vector<engine::Token>(greedy.begin(), greedy.begin() + compared));

  std::printf("%8d  %14.2e  %14.2e  %9.3f  %7d de %d\n",
              count,
              static_cast<double>(worst),
              static_cast<double>(worst / largest),
              static_cast<double>(largest),
              equal,
              compared);
  ++totals.entries;
  totals.tokens += compared;
  totals.equal += equal;
  totals.absolute = std::max(totals.absolute, worst);
  totals.relative = std::max(totals.relative, worst / largest);
}

void check_model(const std::string& model) {
  const std::string directory = std::string(REPO_ROOT) + "/" + model;
  const engine::Weights weights = engine::Weights::load(directory + "/weights.bin");
  const test::Json reference = test::read_json(directory + "/reference.json");
  const engine::Config& config = weights.config();
  EXPECT_TRUE(test::config_of(reference.at("config")) == config);

  std::printf("%s: d_model %d, %d capas, %d cabezas, contexto %d, filtro %d, ventana %d\n",
              model.c_str(),
              config.d_model,
              config.n_layers,
              config.n_heads,
              config.context,
              config.conv_width,
              config.window);
  std::printf("  prompt  error absoluto  error relativo  logit max  tokens iguales\n");
  engine::GpuEngine engine(weights);
  Totals totals;
  for (const test::Json& entry : reference.at("entries").items) {
    check_entry(engine, entry, totals);
  }
  EXPECT_TRUE(totals.entries > 0);
  std::printf("  peor: %.2e absoluto y %.2e relativo; %d de %d tokens iguales en %d prompts",
              static_cast<double>(totals.absolute),
              static_cast<double>(totals.relative),
              totals.equal,
              totals.tokens,
              totals.entries);
  if (totals.skipped > 0) {
    std::printf(
        "; %d mas largos que %d tokens, sin probar en la emulacion", totals.skipped, MAX_TOKENS);
  }
  std::printf("\n");
}

}

int main() {
  std::printf("backend: %s\n", CUDA_BACKEND);
  try {
    for (const char* model : test::REFERENCE_MODELS) {
      check_model(model);
    }
  } catch (const std::exception& error) {
    std::printf("FAIL  gpu_reference_test: %s\n", error.what());
    return 1;
  }
  return test::finish("gpu_reference_test");
}
