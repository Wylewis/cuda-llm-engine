// El motor de GPU contra el de CPU, con modelos minimos de pesos al azar. Con
// los kernels de la primera version, en la emulacion, los dos hacen las mismas
// operaciones en el mismo orden y los logits tienen que ser los mismos bit a
// bit. En la GPU, y con los kernels optimizados, que suman en otro orden, se
// admite la misma diferencia que contra PyTorch (tests/reference.h).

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
using engine::GpuKernels;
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

// Con `exact` tiene que dar los mismos bits; si no, vale la tolerancia.
bool same_logits(const std::vector<float>& actual, const std::vector<float>& expected, bool exact) {
  if (exact && actual != expected) {
    return false;
  }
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
  return error <= static_cast<double>(test::RELATIVE_TOLERANCE) * largest;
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

void test_matches_cpu(GpuKernels kernels) {
  const bool same_bits = kernels.same_bits();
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
    GpuEngine gpu(weights, kernels);
    EXPECT_TRUE(gpu.config() == config);
    const std::vector<Token> tokens = sample_tokens(config.context, config.vocab_size, ++seed);
    // De mayor a menor: lo que dejo una secuencia larga en la memoria de
    // trabajo no puede cambiar el resultado de una corta.
    engine::GpuCache reused = gpu.new_cache();
    for (const int count : {config.context, 7, 3, 1}) {
      const std::vector<float> full = gpu.forward(tokens.data(), count);
      EXPECT_TRUE(
          same_logits(full, cpu.forward(tokens.data(), count), BY_BACKEND(false, same_bits)));
      // Con los kernels de la primera version las cuentas de una fila no
      // dependen de cuantas haya: la ultima es identica tambien en la GPU.
      const std::vector<float> last(full.end() - config.vocab_size, full.end());
      engine::GpuCache cache = gpu.new_cache();
      EXPECT_TRUE(same_logits(gpu.prefill(tokens.data(), count, cache), last, same_bits));
      EXPECT_TRUE(cache.pos() == count);
      // Una secuencia que vuelve a empezar no ve nada de la anterior.
      reused.rewind(0);
      EXPECT_TRUE(same_logits(gpu.prefill(tokens.data(), count, reused), last, same_bits));
    }
  }
}

// El mismo resultado entrando los tokens de a uno, o en partes, que todos
// juntos.
void test_decode_matches_forward(GpuKernels kernels) {
  const bool same_bits = kernels.same_bits();
  const Config configs[] = {
      small_config(), small_config(5), small_config(0, 1), small_config(3, 6)};
  std::uint32_t seed = 100;
  for (const Config& config : configs) {
    // Los kernels optimizados sincronizan sus hilos muchas veces y la emulacion
    // los hace muy lentos: ahi alcanza con un modelo.
    if (BY_BACKEND(false, !same_bits) && seed > 100) {
      break;
    }
    const Weights weights = engine::random_weights(config, ++seed);
    GpuEngine gpu(weights, kernels);
    const int count = config.context;
    const std::vector<Token> tokens = sample_tokens(count, config.vocab_size, ++seed);
    const std::vector<float> full = gpu.forward(tokens.data(), count);
    const auto row = [&](int p) {
      const auto begin = full.begin() + static_cast<std::ptrdiff_t>(p) * config.vocab_size;
      return std::vector<float>(begin, begin + config.vocab_size);
    };
    for (const int prompt : {5, 1, 2, count - 1}) {
      if (BY_BACKEND(false, !same_bits) && prompt != 5) {
        break;
      }
      engine::GpuCache cache = gpu.new_cache();
      EXPECT_TRUE(
          same_logits(gpu.prefill(tokens.data(), prompt, cache), row(prompt - 1), same_bits));
      for (int p = prompt; p < count; ++p) {
        EXPECT_TRUE(same_logits(
            gpu.decode_step(tokens[static_cast<std::size_t>(p)], cache), row(p), same_bits));
      }
      EXPECT_TRUE(cache.pos() == count);
    }
    engine::GpuCache parts = gpu.new_cache();
    gpu.prefill(tokens.data(), 2, parts);
    gpu.prefill(tokens.data() + 2, 3, parts);
    EXPECT_TRUE(
        same_logits(gpu.prefill(tokens.data() + 5, count - 5, parts), row(count - 1), same_bits));

    // Dos secuencias que avanzan intercaladas no se mezclan.
    engine::GpuCache a = gpu.new_cache();
    engine::GpuCache b = gpu.new_cache();
    const std::vector<Token> other = sample_tokens(4, config.vocab_size, ++seed);
    const std::vector<float> other_full = gpu.forward(other.data(), 4);
    gpu.prefill(tokens.data(), 3, a);
    gpu.prefill(other.data(), 3, b);
    EXPECT_TRUE(same_logits(gpu.decode_step(tokens[3], a), row(3), same_bits));
    EXPECT_TRUE(
        same_logits(gpu.decode_step(other[3], b),
                    std::vector<float>(other_full.end() - config.vocab_size, other_full.end()),
                    same_bits));

    // Generar, contra la CPU, hasta llenar el contexto.
    EXPECT_TRUE(gpu.generate_greedy(tokens.data(), 2, 100) ==
                CpuEngine(weights).generate_greedy(tokens.data(), 2, 100));
    EXPECT_TRUE(gpu.generate_greedy(tokens.data(), 2, 3).size() == 3);
  }
}

// Varias secuencias de distinto largo en un mismo paso, que entran y salen,
// dan lo mismo que cada una por su cuenta en la CPU.
void test_batch() {
  const Config configs[] = {small_config(3, 4), small_config(0, 1)};
  std::uint32_t seed = 200;
  for (const Config& config : configs) {
    const Weights weights = engine::random_weights(config, ++seed);
    const CpuEngine cpu(weights);
    GpuEngine gpu(weights);
    const engine::Sampling kinds[] = {{0.f, 0, 1.f}, {1.f, 0, 0.9f}, {0.8f, 5, 1.f}};

    struct Sequence {
      std::vector<Token> tokens;
      engine::GpuCache cache;
      engine::Sampling sampling;
    };

    std::vector<Sequence> sequences;
    // Un cache que ya uso otra secuencia: no tiene que quedar nada de ella.
    engine::GpuCache used = gpu.new_cache();
    const std::vector<Token> other = sample_tokens(9, config.vocab_size, ++seed);
    gpu.prefill(other.data(), 9, used);
    used.rewind(0);
    for (const int length : {1, 7, 4}) {
      const bool reuse = sequences.empty();
      sequences.push_back({sample_tokens(length, config.vocab_size, ++seed),
                           reuse ? std::move(used) : gpu.new_cache(),
                           kinds[sequences.size()]});
      Sequence& sequence = sequences.back();
      // Lo que falta procesar es siempre el ultimo token.
      if (length > 1) {
        gpu.prefill(sequence.tokens.data(), length - 1, sequence.cache);
      }
    }
    for (int step = 0; step < 5; ++step) {
      std::vector<engine::BatchEntry> entries;
      for (Sequence& sequence : sequences) {
        const float u = engine::uniform(9, sequence.tokens.size());
        entries.push_back({&sequence.cache, sequence.tokens.back(), sequence.sampling, u});
      }
      std::vector<float> logits;
      const std::vector<Token> next = gpu.decode_batch(entries, &logits);
      EXPECT_TRUE(next.size() == sequences.size());
      for (std::size_t i = 0; i < sequences.size(); ++i) {
        Sequence& sequence = sequences[i];
        const int count = static_cast<int>(sequence.tokens.size());
        const std::vector<float> full = cpu.forward(sequence.tokens.data(), count);
        const std::vector<float> expected(full.end() - config.vocab_size, full.end());
        const auto begin = logits.begin() + static_cast<std::ptrdiff_t>(i) * config.vocab_size;
        EXPECT_TRUE(same_logits({begin, begin + config.vocab_size}, expected, false));
        EXPECT_TRUE(
            next[i] ==
            engine::sample(expected.data(), config.vocab_size, sequence.sampling, entries[i].u));
        EXPECT_TRUE(sequence.cache.pos() == count);
        sequence.tokens.push_back(next[i]);
      }
      if (step == 2) {
        sequences.erase(sequences.begin() + 1);  // una termina y las otras siguen
      }
    }

    // Elegir al final del prefill, y los errores.
    engine::GpuCache cache = gpu.new_cache();
    const std::vector<Token> prompt = sample_tokens(6, config.vocab_size, ++seed);
    const std::vector<float> full = cpu.forward(prompt.data(), 6);
    EXPECT_TRUE(
        gpu.prefill_and_choose(prompt.data(), 6, cache, kinds[1], 0.4f) ==
        engine::sample(full.data() + 5 * config.vocab_size, config.vocab_size, kinds[1], 0.4f));
    EXPECT_TRUE(gpu.max_batch() == config.context);
    EXPECT_TRUE(throws<std::invalid_argument>([&] {
      gpu.decode_batch({});
    }));
    const engine::BatchEntry entry = {&cache, 1, kinds[0], 0.f};
    EXPECT_TRUE(throws<std::invalid_argument>([&] {
      gpu.decode_batch({entry, entry});
    }));
    EXPECT_TRUE(cache.pos() == 6);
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
  EXPECT_TRUE(same_logits(gpu->forward(tokens.data(), 5), expected, false));
}

void test_profile() {
  const Config config = small_config();
  const Weights weights = engine::random_weights(config, 40);
  const std::vector<Token> tokens = sample_tokens(6, config.vocab_size, 41);

  // Las operaciones de una capa con los kernels de la primera version y con los
  // optimizados, que hacen varias en uno.
  const std::vector<std::string> naive = {"layer_norm",
                                          "causal_conv",
                                          "shift_history",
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
                                          "add"};
  const std::vector<std::string> optimized = {"layer_norm",
                                              "causal_conv",
                                              "shift_history",
                                              "layer_norm",
                                              "linear_qkv",
                                              "store_kv",
                                              "attention",
                                              "linear_proj",
                                              "layer_norm",
                                              "linear_fc1",
                                              "linear_fc2"};
  for (const bool opt : {false, true}) {
    GpuEngine gpu(weights, opt ? GpuKernels{} : GpuKernels::naive());
    engine::GpuCache cache = gpu.new_cache();
    const std::vector<engine::OpTime> times = gpu.profile(tokens.data(), 6, cache);
    EXPECT_TRUE(cache.pos() == 6);
    std::vector<std::string> expected = {"upload_tokens", "embed"};
    for (int layer = 0; layer < config.n_layers; ++layer) {
      const std::vector<std::string>& ops = opt ? optimized : naive;
      expected.insert(expected.end(), ops.begin(), ops.end());
    }
    for (const char* op : {"layer_norm", "linear_logits", "download_logits"}) {
      expected.push_back(op);
    }
    std::vector<std::string> actual;
    bool all_positive = true;
    for (const engine::OpTime& time : times) {
      actual.push_back(time.op);
      all_positive = all_positive && time.us >= 0.0;
    }
    EXPECT_TRUE(actual == expected);
    EXPECT_TRUE(all_positive);
  }
}

// Cada optimizacion por separado, que es como se miden, da lo mismo.
void test_each_optimization() {
  const Config config = small_config(5);
  const Weights weights = engine::random_weights(config, 60);
  const std::vector<Token> tokens = sample_tokens(9, config.vocab_size, 61);
  const std::vector<float> expected = CpuEngine(weights).forward(tokens.data(), 9);
  for (const GpuKernels kernels : {GpuKernels{true, false, false, false},
                                   GpuKernels{false, true, false, false},
                                   GpuKernels{false, false, true, false},
                                   GpuKernels{false, false, false, true},
                                   GpuKernels{true, false, false, true}}) {
    GpuEngine gpu(weights, kernels);
    EXPECT_TRUE(same_logits(gpu.forward(tokens.data(), 9), expected, false));
  }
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
    gpu.forward(tokens.data(), config.context + 1);
  }));
  engine::GpuCache cache = gpu.new_cache();
  EXPECT_TRUE(throws<std::invalid_argument>([&] {
    gpu.prefill(&outside, 1, cache);
  }));
  EXPECT_TRUE(throws<std::invalid_argument>([&] {
    gpu.profile(&outside, 1, cache);
  }));
  // Con el contexto lleno no entra otro token, y el intento no cambia nada.
  gpu.prefill(tokens.data(), config.context, cache);
  EXPECT_TRUE(throws<std::length_error>([&] {
    gpu.decode_step(tokens[0], cache);
  }));
  EXPECT_TRUE(cache.pos() == config.context);
}

}

int main() {
  for (const GpuKernels kernels : {GpuKernels::naive(), GpuKernels{}}) {
    test_matches_cpu(kernels);
    test_decode_matches_forward(kernels);
  }
  test_batch();
  test_weights_can_go_away();
  test_profile();
  test_each_optimization();
  test_rejects_bad_sequences();
  std::printf("backend: %s | mayor diferencia con la CPU, relativa al mayor logit: %.2g\n",
              CUDA_BACKEND,
              worst_relative);
  return test::finish("gpu_engine_test");
}
