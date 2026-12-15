// El motor de CPU contra PyTorch. Para cada prompt de un reference.json
// compara los logits de la ultima posicion y los tokens que el modelo genera
// eligiendo siempre el mas probable. Lo hace con el modelo entrenado y con los
// modelos minimos de tests/fixtures, que cubren lo que el entrenado no usa.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <functional>
#include <string>
#include <vector>

#include "expect.h"
#include "json.h"
#include "src/engine/cpu_engine.h"
#include "src/engine/weights.h"

namespace {

// El enunciado propone alrededor de 1e-3 de error absoluto en FP32. Aqui se
// exige diez veces menos, y ademas un error relativo al mayor logit de 1e-5:
// el motor hace las mismas operaciones que PyTorch y solo cambia el orden de
// las sumas, y lo medido queda cerca de 1e-5 y de 1e-6 (la entrada 5 de la
// bitacora). El limite relativo es el que vale para los modelos con pesos al
// azar, cuyos logits son de decimas.
constexpr float ABSOLUTE_TOLERANCE = 1e-4f;
constexpr float RELATIVE_TOLERANCE = 1e-5f;

const char* const MODELS[] = {
    "models/tinystories",
    "tests/fixtures/window",
    "tests/fixtures/narrow",
    "tests/fixtures/wide_conv",
};

std::vector<engine::Token> tokens_of(const test::Json& list) {
  std::vector<engine::Token> tokens;
  for (const test::Json& item : list.items) {
    tokens.push_back(static_cast<engine::Token>(item.number));
  }
  return tokens;
}

engine::Config config_of(const test::Json& json) {
  engine::Config config;
  config.vocab_size = static_cast<int>(json.at("vocab_size").number);
  config.d_model = static_cast<int>(json.at("d_model").number);
  config.n_layers = static_cast<int>(json.at("n_layers").number);
  config.n_heads = static_cast<int>(json.at("n_heads").number);
  config.context = static_cast<int>(json.at("context").number);
  config.conv_width = static_cast<int>(json.at("conv_width").number);
  config.window = static_cast<int>(json.at("window").number);
  return config;
}

// Cuanto le saca el logit mas alto al segundo: si es muy poco, un token
// distinto al de PyTorch es un empate y no un error.
float lead_of_best(const std::vector<float>& logits) {
  std::vector<float> sorted = logits;
  std::partial_sort(sorted.begin(), sorted.begin() + 2, sorted.end(), std::greater<float>());
  return sorted[0] - sorted[1];
}

void check_entry(const engine::CpuEngine& engine, const test::Json& entry) {
  const std::vector<engine::Token> prompt = tokens_of(entry.at("prompt"));
  const std::vector<engine::Token> expected_greedy = tokens_of(entry.at("greedy"));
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
  EXPECT_TRUE(worst <= ABSOLUTE_TOLERANCE);
  EXPECT_TRUE(worst <= RELATIVE_TOLERANCE * largest);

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

void check_model(const std::string& model) {
  const std::string directory = std::string(REPO_ROOT) + "/" + model;
  const engine::Weights weights = engine::Weights::load(directory + "/weights.bin");
  const test::Json reference = test::read_json(directory + "/reference.json");
  const engine::Config& config = weights.config();
  EXPECT_TRUE(config_of(reference.at("config")) == config);

  std::printf("%s: d_model %d, %d capas, %d cabezas, contexto %d, filtro %d, ventana %d\n",
              model.c_str(),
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

  const Kind kinds[] = {
      {"capas lineales de referencia", engine::LinearKernel::Reference, 1},
      {"capas lineales rapidas", engine::LinearKernel::Fast, 1},
      {"capas lineales rapidas, 4 hilos", engine::LinearKernel::Fast, 4},
  };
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

int main() {
  try {
    for (const char* model : MODELS) {
      check_model(model);
    }
    std::printf("limites: %.0e de error absoluto y %.0e de error relativo al mayor logit\n",
                static_cast<double>(ABSOLUTE_TOLERANCE),
                static_cast<double>(RELATIVE_TOLERANCE));
  } catch (const std::exception& error) {
    std::printf("FAIL  reference_test: %s\n", error.what());
    return 1;
  }
  return test::finish("reference_test");
}
