// El motor de GPU contra el de CPU, con modelos minimos de pesos al azar. En la
// emulacion los dos hacen las mismas operaciones en el mismo orden y los logits
// tienen que ser los mismos bit a bit. En la GPU se admite la misma diferencia
// que contra PyTorch (tests/reference.h).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "cuda_compat.h"
#include "expect.h"
#include "reference.h"
#include "src/engine/cpu_engine.h"
#include "src/engine/gpu_engine.h"
#include "src/engine/weights.h"

namespace {

using engine::Config;
using engine::CpuEngine;
using engine::GpuEngine;
using engine::Token;
using engine::Weights;

double worst_relative = 0.0;

Config small_config(int window = 0, int conv_width = 4) {
  Config config;
  config.vocab_size = 40;
  config.d_model = 16;
  config.n_layers = 2;
  config.n_heads = 2;
  config.context = 12;
  config.conv_width = conv_width;
  config.window = window;
  return config;
}

std::vector<Token> sample_tokens(int count, int vocab_size, std::uint32_t seed) {
  std::vector<Token> tokens(static_cast<std::size_t>(count));
  std::uint32_t state = seed;
  for (Token& token : tokens) {
    state = state * 1664525u + 1013904223u;
    token = static_cast<Token>((state >> 16) % static_cast<std::uint32_t>(vocab_size));
  }
  return tokens;
}

bool same_logits(const std::vector<float>& actual, const std::vector<float>& expected) {
  if (actual.size() != expected.size()) {
    return false;
  }
  double error = 0.0;
  double largest = 0.0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const double difference =
        std::fabs(static_cast<double>(actual[i]) - static_cast<double>(expected[i]));
    // Negado a proposito: un NaN tampoco pasa.
    if (!(difference <= static_cast<double>(test::ABSOLUTE_TOLERANCE))) {
      return false;
    }
    error = std::max(error, difference);
    largest = std::max(largest, std::fabs(static_cast<double>(expected[i])));
  }
  worst_relative = std::max(worst_relative, error / largest);
  return BY_BACKEND(error <= static_cast<double>(test::RELATIVE_TOLERANCE) * largest,
                    actual == expected);
}

template <class Exception, class Action>
bool throws(Action&& action) {
  try {
    action();
  } catch (const Exception&) {
    return true;
  }
  return false;
}

void test_matches_cpu() {
  const Config configs[] = {
      small_config(),
      small_config(5),     // ventana mas corta que la secuencia
      small_config(0, 1),  // la convolucion no mira hacia atras
      small_config(3, 6),  // mas historial que filas en los prompts cortos
  };
  std::uint32_t seed = 10;
  for (const Config& config : configs) {
    const Weights weights = engine::random_weights(config, ++seed);
    const CpuEngine cpu(weights);
    GpuEngine gpu(weights);
    EXPECT_TRUE(gpu.config() == config);
    const std::vector<Token> tokens = sample_tokens(config.context, config.vocab_size, ++seed);
    // De mayor a menor: lo que dejo una secuencia larga en la memoria de
    // trabajo no puede cambiar el resultado de una corta.
    for (const int count : {config.context, 7, 3, 1}) {
      const std::vector<float> full = gpu.forward(tokens.data(), count);
      EXPECT_TRUE(same_logits(full, cpu.forward(tokens.data(), count)));
      // Los mismos kernels sobre los mismos datos: la ultima fila es identica
      // tambien en la GPU.
      const std::vector<float> last(full.end() - config.vocab_size, full.end());
      EXPECT_TRUE(gpu.prefill(tokens.data(), count) == last);
    }
  }
}

// El motor se queda con una copia de los pesos.
void test_weights_can_go_away() {
  const Config config = small_config();
  const std::vector<Token> tokens = sample_tokens(5, config.vocab_size, 30);
  std::vector<float> expected;
  std::unique_ptr<GpuEngine> gpu;
  {
    const Weights weights = engine::random_weights(config, 31);
    expected = CpuEngine(weights).forward(tokens.data(), 5);
    gpu = std::make_unique<GpuEngine>(weights);
  }
  EXPECT_TRUE(same_logits(gpu->forward(tokens.data(), 5), expected));
}

void test_profile() {
  const Config config = small_config();
  const Weights weights = engine::random_weights(config, 40);
  GpuEngine gpu(weights);
  const std::vector<Token> tokens = sample_tokens(6, config.vocab_size, 41);
  const std::vector<engine::OpTime> times = gpu.profile_prefill(tokens.data(), 6);

  std::vector<std::string> expected = {"upload_tokens", "embed"};
  for (int layer = 0; layer < config.n_layers; ++layer) {
    for (const char* op : {"layer_norm",
                           "causal_conv",
                           "add",
                           "layer_norm",
                           "linear_qkv",
                           "store_kv",
                           "attention_scores",
                           "attention_softmax",
                           "attention_mix",
                           "linear_proj",
                           "add",
                           "layer_norm",
                           "linear_fc1",
                           "gelu",
                           "linear_fc2",
                           "add"}) {
      expected.push_back(op);
    }
  }
  for (const char* op : {"layer_norm", "linear_logits", "download_logits"}) {
    expected.push_back(op);
  }
  bool same_order = times.size() == expected.size();
  bool all_positive = true;
  for (std::size_t i = 0; same_order && i < times.size(); ++i) {
    same_order = times[i].op == expected[i];
    all_positive = all_positive && times[i].us >= 0.0;
  }
  EXPECT_TRUE(same_order);
  EXPECT_TRUE(all_positive);
}

void test_rejects_bad_sequences() {
  const Config config = small_config();
  const Weights weights = engine::random_weights(config, 50);
  GpuEngine gpu(weights);
  const std::vector<Token> tokens = sample_tokens(config.context + 1, config.vocab_size, 51);
  const Token outside = static_cast<Token>(config.vocab_size);
  EXPECT_TRUE(throws<std::invalid_argument>([&] {
    gpu.forward(tokens.data(), 0);
  }));
  EXPECT_TRUE(throws<std::length_error>([&] {
    gpu.prefill(tokens.data(), config.context + 1);
  }));
  EXPECT_TRUE(throws<std::invalid_argument>([&] {
    gpu.prefill(&outside, 1);
  }));
  EXPECT_TRUE(throws<std::invalid_argument>([&] {
    gpu.profile_prefill(&outside, 1);
  }));
}

}

int main() {
  test_matches_cpu();
  test_weights_can_go_away();
  test_profile();
  test_rejects_bad_sequences();
  std::printf("backend: %s | mayor diferencia con la CPU, relativa al mayor logit: %.2g\n",
              CUDA_BACKEND,
              worst_relative);
  return test::finish("gpu_engine_test");
}
