// El motor de CPU sobre modelos chicos con pesos al azar: lo que tiene que
// cumplir con cualquier peso. Que ademas coincide con PyTorch lo comprueba
// reference_test con el modelo entrenado.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <thread>
#include <vector>

#include "expect.h"
#include "src/engine/cpu_engine.h"
#include "src/engine/cpu_kernels.h"
#include "src/engine/weights.h"

namespace {

using engine::Cache;
using engine::Config;
using engine::CpuEngine;
using engine::LinearKernel;
using engine::Split;
using engine::Token;
using engine::Weights;

template <class Exception, class Action>
bool throws(Action&& action) {
  try {
    action();
  } catch (const Exception&) {
    return true;
  }
  return false;
}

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

// La fila `row` de una matriz de logits.
std::vector<float> row_of(const std::vector<float>& logits, int row, int vocab_size) {
  const auto begin = logits.begin() + static_cast<std::ptrdiff_t>(row) * vocab_size;
  return std::vector<float>(begin, begin + vocab_size);
}

bool all_finite(const std::vector<float>& values) {
  for (const float value : values) {
    if (!std::isfinite(value)) {
      return false;
    }
  }
  return true;
}

// Las configuraciones sobre las que se repiten las pruebas del cache: sin
// ventana, con ventana, y con filtros de convolucion de una y de dos posiciones.
std::vector<Config> configs() {
  return {small_config(), small_config(3), small_config(1), small_config(0, 1), small_config(5, 2)};
}

void test_forward_shape() {
  const Config config = small_config();
  const Weights weights = engine::random_weights(config, 1);
  const CpuEngine engine(weights);
  const std::vector<Token> tokens = sample_tokens(7, config.vocab_size, 2);
  const std::vector<float> logits = engine.forward(tokens.data(), 7);
  EXPECT_TRUE(logits.size() == static_cast<std::size_t>(7 * config.vocab_size));
  EXPECT_TRUE(all_finite(logits));
  EXPECT_TRUE(engine.config() == config);
}

void test_cache_matches_forward() {
  for (const Config& config : configs()) {
    const Weights weights = engine::random_weights(config, 3);
    const CpuEngine engine(weights);
    const int count = config.context;
    const std::vector<Token> tokens = sample_tokens(count, config.vocab_size, 4);
    const std::vector<float> full = engine.forward(tokens.data(), count);

    // El prefill de todo el prompt da los logits de la ultima posicion.
    Cache cache = engine.new_cache();
    EXPECT_TRUE(engine.prefill(tokens.data(), count, cache) ==
                row_of(full, count - 1, config.vocab_size));
    EXPECT_TRUE(cache.pos == count);

    // Un token por vez desde el principio.
    cache = engine.new_cache();
    for (int p = 0; p < count; ++p) {
      EXPECT_TRUE(engine.decode_step(tokens[static_cast<std::size_t>(p)], cache) ==
                  row_of(full, p, config.vocab_size));
      EXPECT_TRUE(cache.pos == p + 1);
    }

    // Prefill de un prompt de cada largo y decode del resto.
    for (int prompt = 1; prompt < count; ++prompt) {
      cache = engine.new_cache();
      EXPECT_TRUE(engine.prefill(tokens.data(), prompt, cache) ==
                  row_of(full, prompt - 1, config.vocab_size));
      for (int p = prompt; p < count; ++p) {
        EXPECT_TRUE(engine.decode_step(tokens[static_cast<std::size_t>(p)], cache) ==
                    row_of(full, p, config.vocab_size));
      }
    }

    // El prompt puede entrar en varias partes.
    cache = engine.new_cache();
    engine.prefill(tokens.data(), 2, cache);
    engine.prefill(tokens.data() + 2, 5, cache);
    EXPECT_TRUE(engine.prefill(tokens.data() + 7, 3, cache) == row_of(full, 9, config.vocab_size));
  }
}

void test_fast_linear_gives_the_same_logits() {
  // Con las capas lineales rapidas el motor da los mismos numeros, bit a bit:
  // en el forward, en el prefill por partes, en el decode y al generar.
  for (const Config& config : configs()) {
    const Weights weights = engine::random_weights(config, 19);
    const CpuEngine reference(weights);
    const CpuEngine fast(weights, LinearKernel::Fast);
    const int count = config.context;
    const std::vector<Token> tokens = sample_tokens(count, config.vocab_size, 20);

    const std::vector<float> expected = reference.forward(tokens.data(), count);
    EXPECT_TRUE(fast.forward(tokens.data(), count) == expected);
    // Largos que no son multiplos de 4, para pasar por las filas sueltas.
    for (const int length : {1, 2, 3, 5, 6, 7}) {
      EXPECT_TRUE(fast.forward(tokens.data(), length) == reference.forward(tokens.data(), length));
    }

    Cache cache = fast.new_cache();
    EXPECT_TRUE(fast.prefill(tokens.data(), 5, cache) == row_of(expected, 4, config.vocab_size));
    for (int p = 5; p < count; ++p) {
      EXPECT_TRUE(fast.decode_step(tokens[static_cast<std::size_t>(p)], cache) ==
                  row_of(expected, p, config.vocab_size));
    }

    EXPECT_TRUE(fast.generate_greedy(tokens.data(), 3, 6) ==
                reference.generate_greedy(tokens.data(), 3, 6));
  }
}

// Todo lo que hace `engine` tiene que dar exactamente lo mismo que `reference`.
void expect_same_results(const CpuEngine& engine, const CpuEngine& reference) {
  const Config& config = reference.config();
  const int count = config.context;
  const std::vector<Token> tokens = sample_tokens(count, config.vocab_size, 20);

  const std::vector<float> expected = reference.forward(tokens.data(), count);
  EXPECT_TRUE(engine.forward(tokens.data(), count) == expected);
  for (const int length : {1, 2, 3, 5, 6, 7}) {
    EXPECT_TRUE(engine.forward(tokens.data(), length) == reference.forward(tokens.data(), length));
  }

  Cache cache = engine.new_cache();
  EXPECT_TRUE(engine.prefill(tokens.data(), 5, cache) == row_of(expected, 4, config.vocab_size));
  for (int p = 5; p < count; ++p) {
    EXPECT_TRUE(engine.decode_step(tokens[static_cast<std::size_t>(p)], cache) ==
                row_of(expected, p, config.vocab_size));
  }

  EXPECT_TRUE(engine.generate_greedy(tokens.data(), 3, 6) ==
              reference.generate_greedy(tokens.data(), 3, 6));
}

void test_threads_give_the_same_logits() {
  // Con cualquier cantidad de hilos, y repartiendo siempre o solo cuando
  // conviene, el motor da los mismos numeros que en un hilo, bit a bit.
  std::vector<Config> models = configs();
  // Uno bastante grande para que Split::WhenWorthIt llegue a repartir las capas
  // lineales, la atencion y la GELU.
  Config larger;
  larger.vocab_size = 128;
  larger.d_model = 128;
  larger.n_layers = 2;
  larger.n_heads = 4;
  larger.context = 128;
  larger.conv_width = 4;
  larger.window = 0;
  models.push_back(larger);
  larger.window = 24;
  models.push_back(larger);

  for (const Config& config : models) {
    const Weights weights = engine::random_weights(config, 19);
    const CpuEngine reference(weights);
    for (const int threads : {2, 3, 5}) {
      for (const Split split : {Split::WhenWorthIt, Split::Always}) {
        const CpuEngine engine(weights, LinearKernel::Fast, threads, split);
        EXPECT_TRUE(engine.threads() == threads);
        expect_same_results(engine, reference);
      }
    }
  }
}

void test_one_engine_from_several_threads() {
  // Dos hilos usan a la vez el mismo motor, cada uno con su secuencia: sus
  // operaciones comparten los hilos del motor sin mezclarse.
  Config config;
  config.vocab_size = 64;
  config.d_model = 32;
  config.n_layers = 2;
  config.n_heads = 2;
  config.context = 24;
  config.conv_width = 4;
  config.window = 0;
  const Weights weights = engine::random_weights(config, 23);
  const CpuEngine reference(weights);
  const CpuEngine engine(weights, LinearKernel::Fast, 3, Split::Always);

  std::vector<std::vector<float>> results(2);
  std::vector<std::vector<Token>> prompts;
  for (std::uint32_t seed : {31u, 32u}) {
    prompts.push_back(sample_tokens(config.context, config.vocab_size, seed));
  }
  std::vector<std::thread> callers;
  for (std::size_t index = 0; index < 2; ++index) {
    callers.emplace_back([&, index] {
      results[index] = engine.forward(prompts[index].data(), config.context);
    });
  }
  for (std::thread& caller : callers) {
    caller.join();
  }
  for (std::size_t index = 0; index < 2; ++index) {
    EXPECT_TRUE(results[index] == reference.forward(prompts[index].data(), config.context));
  }
}

void test_forward_is_causal() {
  const Config config = small_config();
  const Weights weights = engine::random_weights(config, 5);
  const CpuEngine engine(weights);
  const std::vector<Token> tokens = sample_tokens(10, config.vocab_size, 6);
  const std::vector<float> logits = engine.forward(tokens.data(), 10);

  // Cambiar los tokens desde la posicion 6 no toca los logits anteriores.
  std::vector<Token> changed = tokens;
  for (std::size_t p = 6; p < changed.size(); ++p) {
    changed[p] = static_cast<Token>((changed[p] + 1) % config.vocab_size);
  }
  const std::vector<float> changed_logits = engine.forward(changed.data(), 10);
  for (int p = 0; p < 6; ++p) {
    EXPECT_TRUE(row_of(changed_logits, p, config.vocab_size) ==
                row_of(logits, p, config.vocab_size));
  }
  EXPECT_TRUE(row_of(changed_logits, 6, config.vocab_size) != row_of(logits, 6, config.vocab_size));

  // Y un prefijo da los mismos logits que la secuencia entera.
  const std::vector<float> prefix = engine.forward(tokens.data(), 4);
  for (int p = 0; p < 4; ++p) {
    EXPECT_TRUE(row_of(prefix, p, config.vocab_size) == row_of(logits, p, config.vocab_size));
  }
}

void test_window() {
  // La cantidad de pesos no depende de la ventana: la misma semilla da el
  // mismo modelo con otra atencion.
  const Config full = small_config(0);
  const std::vector<Token> tokens = sample_tokens(full.context, full.vocab_size, 8);
  const auto logits_with = [&tokens](int window) {
    const Config config = small_config(window);
    const Weights weights = engine::random_weights(config, 7);
    return CpuEngine(weights).forward(tokens.data(), config.context);
  };
  const std::vector<float> reference = logits_with(0);

  // Una ventana que cubre todo el contexto es lo mismo que no tenerla.
  EXPECT_TRUE(logits_with(full.context) == reference);
  EXPECT_TRUE(logits_with(full.context + 5) == reference);

  // Una mas corta cambia el resultado, pero solo desde donde empieza a recortar.
  const std::vector<float> windowed = logits_with(3);
  for (int p = 0; p < 3; ++p) {
    EXPECT_TRUE(row_of(windowed, p, full.vocab_size) == row_of(reference, p, full.vocab_size));
  }
  EXPECT_TRUE(row_of(windowed, 3, full.vocab_size) != row_of(reference, 3, full.vocab_size));
}

void test_generate_greedy() {
  for (const Config& config : configs()) {
    const Weights weights = engine::random_weights(config, 9);
    const CpuEngine engine(weights);
    const std::vector<Token> prompt = sample_tokens(4, config.vocab_size, 10);

    // Lo mismo sin cache: el forward entero para cada token nuevo.
    std::vector<Token> sequence = prompt;
    std::vector<Token> expected;
    for (int i = 0; i < 5; ++i) {
      const int length = static_cast<int>(sequence.size());
      const std::vector<float> logits = engine.forward(sequence.data(), length);
      const std::vector<float> last = row_of(logits, length - 1, config.vocab_size);
      expected.push_back(static_cast<Token>(engine::cpu::argmax(last.data(), config.vocab_size)));
      sequence.push_back(expected.back());
    }
    EXPECT_TRUE(engine.generate_greedy(prompt.data(), 4, 5) == expected);
    EXPECT_TRUE(engine.generate_greedy(prompt.data(), 4, 0).empty());
  }

  // Se detiene cuando el contexto se llena: de un prompt de n tokens salen,
  // como mucho, context - n + 1.
  const Config config = small_config();
  const Weights weights = engine::random_weights(config, 11);
  const CpuEngine engine(weights);
  const std::vector<Token> tokens = sample_tokens(config.context, config.vocab_size, 12);
  EXPECT_TRUE(engine.generate_greedy(tokens.data(), config.context, 50).size() == 1);
  EXPECT_TRUE(engine.generate_greedy(tokens.data(), config.context - 1, 50).size() == 2);
  EXPECT_TRUE(engine.generate_greedy(tokens.data(), 1, 50).size() ==
              static_cast<std::size_t>(config.context));
  EXPECT_TRUE(engine.generate_greedy(tokens.data(), 1, 3).size() == 3);
}

void test_sequences_are_independent() {
  // Dos secuencias intercaladas sobre el mismo motor dan lo que cada una por separado.
  const Config config = small_config(3);
  const Weights weights = engine::random_weights(config, 13);
  const CpuEngine engine(weights);
  const std::vector<Token> first = sample_tokens(8, config.vocab_size, 14);
  const std::vector<Token> second = sample_tokens(8, config.vocab_size, 15);
  const std::vector<float> first_logits = engine.forward(first.data(), 8);
  const std::vector<float> second_logits = engine.forward(second.data(), 8);

  Cache first_cache = engine.new_cache();
  Cache second_cache = engine.new_cache();
  for (int p = 0; p < 8; ++p) {
    EXPECT_TRUE(engine.decode_step(first[static_cast<std::size_t>(p)], first_cache) ==
                row_of(first_logits, p, config.vocab_size));
    EXPECT_TRUE(engine.decode_step(second[static_cast<std::size_t>(p)], second_cache) ==
                row_of(second_logits, p, config.vocab_size));
  }
}

void test_new_cache() {
  const Config config = small_config(0, 4);
  const Weights weights = engine::random_weights(config, 16);
  const Cache cache = CpuEngine(weights).new_cache();
  EXPECT_TRUE(cache.pos == 0);
  EXPECT_TRUE(cache.keys.size() == 2 && cache.values.size() == 2 && cache.conv_history.size() == 2);
  EXPECT_TRUE(cache.keys[0].size() == static_cast<std::size_t>(config.context * config.d_model));
  EXPECT_TRUE(cache.values[1].size() == static_cast<std::size_t>(config.context * config.d_model));
  EXPECT_TRUE(cache.conv_history[0].size() == static_cast<std::size_t>(3 * config.d_model));
}

void test_rejects_invalid_input() {
  const Config config = small_config();
  const Weights weights = engine::random_weights(config, 17);
  const CpuEngine engine(weights);
  const std::vector<Token> tokens = sample_tokens(config.context + 1, config.vocab_size, 18);

  EXPECT_TRUE(throws<std::invalid_argument>([&] {
    engine.forward(tokens.data(), 0);
  }));
  EXPECT_TRUE(throws<std::length_error>([&] {
    engine.forward(tokens.data(), config.context + 1);
  }));
  const Token outside = static_cast<Token>(config.vocab_size);
  EXPECT_TRUE(throws<std::invalid_argument>([&] {
    engine.forward(&outside, 1);
  }));

  EXPECT_TRUE(engine.threads() == 1);
  EXPECT_TRUE(throws<std::invalid_argument>([&] {
    const CpuEngine no_threads(weights, LinearKernel::Fast, 0);
  }));
  // Varios hilos solo con las capas lineales rapidas.
  EXPECT_TRUE(throws<std::invalid_argument>([&] {
    const CpuEngine slow_threads(weights, LinearKernel::Reference, 2);
  }));

  // Con el contexto lleno no entra otro token, y el intento no cambia la cache.
  Cache cache = engine.new_cache();
  engine.prefill(tokens.data(), config.context, cache);
  EXPECT_TRUE(throws<std::length_error>([&] {
    engine.decode_step(tokens[0], cache);
  }));
  EXPECT_TRUE(cache.pos == config.context);

  cache = engine.new_cache();
  engine.prefill(tokens.data(), 3, cache);
  EXPECT_TRUE(throws<std::invalid_argument>([&] {
    engine.decode_step(outside, cache);
  }));
  EXPECT_TRUE(cache.pos == 3);
  const std::vector<float> full = engine.forward(tokens.data(), 4);
  EXPECT_TRUE(engine.decode_step(tokens[3], cache) == row_of(full, 3, config.vocab_size));
}

}

int main() {
  test_forward_shape();
  test_cache_matches_forward();
  test_fast_linear_gives_the_same_logits();
  test_threads_give_the_same_logits();
  test_one_engine_from_several_threads();
  test_forward_is_causal();
  test_window();
  test_generate_greedy();
  test_sequences_are_independent();
  test_new_cache();
  test_rejects_invalid_input();
  return test::finish("cpu_engine_test");
}
