// El motor de CPU contra PyTorch. Para cada prompt de un reference.json
// compara los logits de la ultima posicion y los tokens que el modelo genera
// eligiendo siempre el mas probable. Lo hace con el modelo entrenado y con los
// modelos minimos de tests/fixtures, que cubren lo que el entrenado no usa.
//   reference_test [CARPETA...]   otros modelos, en lugar de esos

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "expect.h"
#include "json.h"
#include "reference.h"
#include "src/engine/cpu_engine.h"
#include "src/engine/weights.h"

namespace {

// Cuanto le saca el logit mas alto al segundo: si es muy poco, un token
// distinto al de PyTorch es un empate y no un error.
float lead_of_best(const std::vector<float>& logits) {
  std::vector<float> sorted = logits;
  std::partial_sort(sorted.begin(), sorted.begin() + 2, sorted.end(), std::greater<float>());
  return sorted[0] - sorted[1];
}

void check_entry(const engine::CpuEngine& engine, const test::Json& entry) {
  const std::vector<engine::Token> prompt = test::tokens_of(entry.at("prompt"));
  const std::vector<engine::Token> expected_greedy = test::tokens_of(entry.at("greedy"));
  const test::Json& expected_logits = entry.at("last_logits");
  const int count = static_cast<int>(prompt.size());
  const int vocab_size = engine.config().vocab_size;

  const std::vector<float> logits = engine.forward(prompt.data(), count);
  const float* last = logits.data() + static_cast<std::size_t>(count - 1) * vocab_size;
  EXPECT_TRUE(static_cast<int>(expected_logits.size()) == vocab_size);
  float worst = 0.f;
  float largest = 0.f;
  for (int i = 0; i < vocab_size; ++i) {
    const float expected =
        static_cast<float>(expected_logits.at(static_cast<std::size_t>(i)).number);
    worst = std::max(worst, std::fabs(last[i] - expected));
    largest = std::max(largest, std::fabs(expected));
  }
  EXPECT_TRUE(worst <= test::ABSOLUTE_TOLERANCE);
  EXPECT_TRUE(worst <= test::RELATIVE_TOLERANCE * largest);

  const std::vector<engine::Token> greedy =
      engine.generate_greedy(prompt.data(), count, static_cast<int>(expected_greedy.size()));
  std::size_t equal = 0;
  while (equal < greedy.size() && equal < expected_greedy.size() &&
         greedy[equal] == expected_greedy[equal]) {
    ++equal;
  }
  EXPECT_TRUE(greedy == expected_greedy);

  std::printf("%8d  %14.2e  %14.2e  %9.3f  %7zu de %zu\n",
              count,
              static_cast<double>(worst),
              static_cast<double>(worst / largest),
              static_cast<double>(largest),
              equal,
              expected_greedy.size());

  if (greedy != expected_greedy && equal < expected_greedy.size()) {
    // Los logits de donde salio el primer token distinto, recalculados sin cache.
    std::vector<engine::Token> prefix = prompt;
    prefix.insert(prefix.end(), expected_greedy.begin(), expected_greedy.begin() + equal);
    const int length = static_cast<int>(prefix.size());
    const std::vector<float> all = engine.forward(prefix.data(), length);
    const std::vector<float> row(all.end() - vocab_size, all.end());
    std::printf(
        "          primer token distinto en el paso %zu: el mejor logit le saca %.2e al "
        "segundo\n",
        equal,
        static_cast<double>(lead_of_best(row)));
  }
}

void check_model(const std::string& directory) {
  const engine::Weights weights = engine::Weights::load(directory + "/weights.bin");
  const test::Json reference = test::read_json(directory + "/reference.json");
  const engine::Config& config = weights.config();
  EXPECT_TRUE(test::config_of(reference.at("config")) == config);

  std::printf("%s: d_model %d, %d capas, %d cabezas, contexto %d, filtro %d, ventana %d\n",
              directory.c_str(),
              config.d_model,
              config.n_layers,
              config.n_heads,
              config.context,
              config.conv_width,
              config.window);

  // Con las dos formas de hacer las capas lineales, y la rapida tambien
  // repartida entre varios hilos.
  struct Kind {
    const char* name;
    engine::LinearKernel linear;
    int threads;
  };

  std::vector<Kind> kinds = {
      {"capas lineales de referencia", engine::LinearKernel::Reference, 1},
      {"capas lineales rapidas", engine::LinearKernel::Fast, 1},
      {"capas lineales rapidas, 4 hilos", engine::LinearKernel::Fast, 4},
  };
  if (config.d_model > 256) {
    // Con los modelos grandes un hilo tarda minutos. Las tres formas dan los
    // mismos bits, y eso ya lo exigen las pruebas de los kernels.
    const int threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    kinds = {{"capas lineales rapidas, con todos los hilos", engine::LinearKernel::Fast, threads}};
  }
  for (const Kind& kind : kinds) {
    std::printf("  %s\n", kind.name);
    std::printf("  prompt  error absoluto  error relativo  logit max  tokens iguales\n");
    const engine::CpuEngine engine(weights, kind.linear, kind.threads);
    for (const test::Json& entry : reference.at("entries").items) {
      check_entry(engine, entry);
    }
  }
}

}

int main(int argc, char** argv) {
  try {
    for (const std::string& directory : test::model_directories(argc, argv)) {
      check_model(directory);
    }
    std::printf("limites: %.0e de error absoluto y %.0e de error relativo al mayor logit\n",
                static_cast<double>(test::ABSOLUTE_TOLERANCE),
                static_cast<double>(test::RELATIVE_TOLERANCE));
  } catch (const std::exception& error) {
    std::printf("FAIL  reference_test: %s\n", error.what());
    return 1;
  }
  return test::finish("reference_test");
}
