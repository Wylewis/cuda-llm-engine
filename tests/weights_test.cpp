// La lectura del archivo de pesos: el orden de los tensores, el archivo del
// modelo entrenado y los archivos que tiene que rechazar.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "expect.h"
#include "src/engine/weights.h"

namespace {

using engine::Config;
using engine::LayerWeights;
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

// La configuracion inicial del enunciado.
Config starting_config() {
  Config config;
  config.vocab_size = 1024;
  config.d_model = 256;
  config.n_layers = 6;
  config.n_heads = 4;
  config.context = 256;
  config.conv_width = 4;
  config.window = 0;
  return config;
}

Config tiny_config() {
  Config config;
  config.vocab_size = 5;
  config.d_model = 4;
  config.n_layers = 2;
  config.n_heads = 2;
  config.context = 3;
  config.conv_width = 3;
  config.window = 2;
  return config;
}

// Un archivo de pesos con esa cabecera y esos valores.
void write_weights(const std::string& path,
                   const char* magic,
                   std::uint32_t version,
                   const Config& config,
                   const std::vector<float>& values) {
  const std::int32_t fields[7] = {config.vocab_size,
                                  config.d_model,
                                  config.n_layers,
                                  config.n_heads,
                                  config.context,
                                  config.conv_width,
                                  config.window};
  std::ofstream file(path, std::ios::binary);
  file.write(magic, 4);
  file.write(reinterpret_cast<const char*>(&version), sizeof version);
  file.write(reinterpret_cast<const char*>(fields), sizeof fields);
  file.write(reinterpret_cast<const char*>(values.data()),
             static_cast<std::streamsize>(values.size() * sizeof(float)));
}

std::vector<float> counting(std::size_t count) {
  std::vector<float> values(count);
  for (std::size_t i = 0; i < count; ++i) {
    values[i] = static_cast<float>(i);
  }
  return values;
}

void test_parameter_count() {
  EXPECT_TRUE(Weights::parameter_count(starting_config()) == 5077504);
  // Embeddings (5 + 3) * 4, dos capas de 12 * 16 + 16 * 4 + 4 * 3 y el LayerNorm final.
  EXPECT_TRUE(Weights::parameter_count(tiny_config()) == 32 + 2 * 268 + 8);
}

void test_tensor_order() {
  // Con los valores 0, 1, 2... cada tensor empieza en su posicion dentro del
  // archivo: el orden y los tamanos son los de WEIGHT_ORDER_DOC.
  const Config config = tiny_config();
  const std::size_t count = Weights::parameter_count(config);
  const Weights weights(config, counting(count));
  const std::size_t d = 4;

  std::size_t offset = 0;
  const auto starts_here = [&offset](const float* tensor, std::size_t size) {
    const bool ok = tensor[0] == static_cast<float>(offset) &&
                    tensor[size - 1] == static_cast<float>(offset + size - 1);
    offset += size;
    return ok;
  };

  EXPECT_TRUE(starts_here(weights.tok_emb(), 5 * d));
  EXPECT_TRUE(starts_here(weights.pos_emb(), 3 * d));
  for (int index = 0; index < config.n_layers; ++index) {
    const LayerWeights& layer = weights.layer(index);
    EXPECT_TRUE(starts_here(layer.ln1_weight, d));
    EXPECT_TRUE(starts_here(layer.ln1_bias, d));
    EXPECT_TRUE(starts_here(layer.conv_weight, d * 3));
    EXPECT_TRUE(starts_here(layer.conv_bias, d));
    EXPECT_TRUE(starts_here(layer.ln2_weight, d));
    EXPECT_TRUE(starts_here(layer.ln2_bias, d));
    EXPECT_TRUE(starts_here(layer.qkv_weight, 3 * d * d));
    EXPECT_TRUE(starts_here(layer.qkv_bias, 3 * d));
    EXPECT_TRUE(starts_here(layer.proj_weight, d * d));
    EXPECT_TRUE(starts_here(layer.proj_bias, d));
    EXPECT_TRUE(starts_here(layer.ln3_weight, d));
    EXPECT_TRUE(starts_here(layer.ln3_bias, d));
    EXPECT_TRUE(starts_here(layer.fc1_weight, 4 * d * d));
    EXPECT_TRUE(starts_here(layer.fc1_bias, 4 * d));
    EXPECT_TRUE(starts_here(layer.fc2_weight, 4 * d * d));
    EXPECT_TRUE(starts_here(layer.fc2_bias, d));
  }
  EXPECT_TRUE(starts_here(weights.ln_f_weight(), d));
  EXPECT_TRUE(starts_here(weights.ln_f_bias(), d));
  EXPECT_TRUE(offset == count);
  EXPECT_TRUE(weights.config() == config);
}

void test_move_keeps_the_tensors() {
  const Config config = tiny_config();
  Weights original(config, counting(Weights::parameter_count(config)));
  const Weights moved = std::move(original);
  EXPECT_TRUE(moved.tok_emb()[1] == 1.f);
  EXPECT_TRUE(moved.layer(1).fc2_bias[0] ==
              static_cast<float>(Weights::parameter_count(config) - 12));
}

void test_with_window() {
  const Config config = tiny_config();
  const std::size_t count = Weights::parameter_count(config);
  const Weights weights(config, counting(count));
  const Weights windowed = weights.with_window(7);

  Config expected = config;
  expected.window = 7;
  EXPECT_TRUE(windowed.config() == expected);
  EXPECT_TRUE(weights.config() == config);
  // Una copia de los tensores, no los mismos.
  EXPECT_TRUE(windowed.tok_emb() != weights.tok_emb());
  EXPECT_TRUE(std::memcmp(windowed.tok_emb(), weights.tok_emb(), count * sizeof(float)) == 0);
  EXPECT_TRUE(throws<std::invalid_argument>([&weights] {
    weights.with_window(-1);
  }));
}

void test_rejects_invalid_configurations() {
  const auto build = [](const Config& config) {
    return throws<std::invalid_argument>([&config] {
      Weights weights(config, std::vector<float>(Weights::parameter_count(config)));
    });
  };
  EXPECT_TRUE(!build(tiny_config()));

  Config config = tiny_config();
  config.n_heads = 3;  // no divide a d_model
  EXPECT_TRUE(build(config));
  config = tiny_config();
  config.n_heads = 0;
  EXPECT_TRUE(throws<std::invalid_argument>([&config] {
    Weights weights(config, {});
  }));
  for (int Config::* field : {&Config::vocab_size,
                              &Config::d_model,
                              &Config::n_layers,
                              &Config::context,
                              &Config::conv_width}) {
    config = tiny_config();
    config.*field = 0;
    EXPECT_TRUE(throws<std::invalid_argument>([&config] {
      Weights weights(config, {});
    }));
  }
  config = tiny_config();
  config.window = -1;
  EXPECT_TRUE(build(config));

  // La cantidad de valores tiene que ser exactamente la de la configuracion.
  const std::size_t count = Weights::parameter_count(tiny_config());
  EXPECT_TRUE(throws<std::invalid_argument>([count] {
    Weights weights(tiny_config(), std::vector<float>(count - 1));
  }));
  EXPECT_TRUE(throws<std::invalid_argument>([count] {
    Weights weights(tiny_config(), std::vector<float>(count + 1));
  }));
}

void test_load_files() {
  const std::string path = "weights_test.bin";
  const Config config = tiny_config();
  const std::vector<float> values = counting(Weights::parameter_count(config));
  const auto loads = [&path] {
    return !throws<std::runtime_error>([&path] {
      Weights::load(path);
    });
  };

  write_weights(path, "TLLM", 1, config, values);
  EXPECT_TRUE(loads());
  const Weights weights = Weights::load(path);
  EXPECT_TRUE(weights.config() == config);
  EXPECT_TRUE(weights.tok_emb()[7] == 7.f);
  EXPECT_TRUE(weights.ln_f_bias()[3] == static_cast<float>(values.size() - 1));

  write_weights(path, "TLLX", 1, config, values);
  EXPECT_TRUE(!loads());
  write_weights(path, "TLLM", 2, config, values);
  EXPECT_TRUE(!loads());

  // Un valor de menos, uno de mas y un archivo cortado a mitad de un numero.
  write_weights(path, "TLLM", 1, config, std::vector<float>(values.begin(), values.end() - 1));
  EXPECT_TRUE(!loads());
  std::vector<float> longer = values;
  longer.push_back(0.f);
  write_weights(path, "TLLM", 1, config, longer);
  EXPECT_TRUE(!loads());
  {
    write_weights(path, "TLLM", 1, config, values);
    std::ofstream file(path, std::ios::binary | std::ios::app);
    file.write("x", 1);
  }
  EXPECT_TRUE(!loads());

  // Una cabecera incompleta y una con una configuracion imposible.
  {
    std::ofstream file(path, std::ios::binary);
    file.write("TLLM", 4);
  }
  EXPECT_TRUE(!loads());
  Config broken = config;
  broken.n_heads = 3;
  write_weights(path, "TLLM", 1, broken, values);
  EXPECT_TRUE(!loads());
  broken = config;
  broken.d_model = -4;
  write_weights(path, "TLLM", 1, broken, values);
  EXPECT_TRUE(!loads());

  std::remove(path.c_str());
  EXPECT_TRUE(!loads());
}

void test_trained_model() {
  const std::string path = std::string(REPO_ROOT) + "/models/tinystories/weights.bin";
  const Weights weights = Weights::load(path);
  EXPECT_TRUE(weights.config() == starting_config());

  // El primer y el ultimo numero del archivo son los extremos del modelo.
  std::ifstream file(path, std::ios::binary);
  float first = 0.f;
  float last = 0.f;
  file.seekg(36);
  file.read(reinterpret_cast<char*>(&first), sizeof first);
  file.seekg(-static_cast<std::streamoff>(sizeof last), std::ios::end);
  file.read(reinterpret_cast<char*>(&last), sizeof last);
  EXPECT_TRUE(weights.tok_emb()[0] == first);
  EXPECT_TRUE(weights.ln_f_bias()[255] == last);
}

void test_random_weights() {
  const Config config = tiny_config();
  const std::size_t count = Weights::parameter_count(config);
  const Weights first = engine::random_weights(config, 1);
  const Weights again = engine::random_weights(config, 1);
  const Weights other = engine::random_weights(config, 2);
  EXPECT_TRUE(std::memcmp(first.tok_emb(), again.tok_emb(), count * sizeof(float)) == 0);
  EXPECT_TRUE(std::memcmp(first.tok_emb(), other.tok_emb(), count * sizeof(float)) != 0);

  bool in_range = true;
  bool varied = false;
  for (std::size_t i = 0; i < count; ++i) {
    const float value = first.tok_emb()[i];
    in_range = in_range && value >= -0.25f && value < 0.25f;
    varied = varied || value != first.tok_emb()[0];
  }
  EXPECT_TRUE(in_range);
  EXPECT_TRUE(varied);

  Config broken = config;
  broken.d_model = 0;
  EXPECT_TRUE(throws<std::invalid_argument>([&broken] {
    engine::random_weights(broken, 1);
  }));
}

// Los pesos para medir: como los de un modelo de PyTorch recien creado.
void test_untrained_weights() {
  Config config;
  config.vocab_size = 100;
  config.d_model = 64;
  config.n_layers = 2;
  config.n_heads = 4;
  config.context = 32;
  config.conv_width = 4;
  const Weights weights = engine::untrained_weights(config, 5);
  EXPECT_TRUE(weights.config() == config);
  const auto deviation = [](const float* values, int count) {
    double squares = 0.0;
    for (int i = 0; i < count; ++i) {
      squares += static_cast<double>(values[i]) * values[i];
    }
    return std::sqrt(squares / count);
  };
  const auto all_equal = [](const float* values, int count, float expected) {
    return std::all_of(values, values + count, [expected](float value) {
      return value == expected;
    });
  };
  const int d = config.d_model;
  EXPECT_TRUE(std::fabs(deviation(weights.tok_emb(), 100 * d) - 0.02) < 0.001);
  EXPECT_TRUE(std::fabs(deviation(weights.pos_emb(), 32 * d) - 0.02) < 0.001);
  for (int index = 0; index < config.n_layers; ++index) {
    const engine::LayerWeights& layer = weights.layer(index);
    EXPECT_TRUE(all_equal(layer.ln1_weight, d, 1.f) && all_equal(layer.ln1_bias, d, 0.f));
    EXPECT_TRUE(std::fabs(deviation(layer.conv_weight, 4 * d) - 0.5) < 0.08);
    EXPECT_TRUE(all_equal(layer.conv_bias, d, 0.f));
    EXPECT_TRUE(all_equal(layer.ln2_weight, d, 1.f) && all_equal(layer.ln2_bias, d, 0.f));
    EXPECT_TRUE(std::fabs(deviation(layer.qkv_weight, 3 * d * d) - 0.02) < 0.001);
    EXPECT_TRUE(all_equal(layer.qkv_bias, 3 * d, 0.f));
    EXPECT_TRUE(std::fabs(deviation(layer.proj_weight, d * d) - 0.02) < 0.001);
    EXPECT_TRUE(all_equal(layer.proj_bias, d, 0.f));
    EXPECT_TRUE(all_equal(layer.ln3_weight, d, 1.f) && all_equal(layer.ln3_bias, d, 0.f));
    EXPECT_TRUE(std::fabs(deviation(layer.fc1_weight, 4 * d * d) - 0.02) < 0.001);
    EXPECT_TRUE(all_equal(layer.fc1_bias, 4 * d, 0.f));
    EXPECT_TRUE(std::fabs(deviation(layer.fc2_weight, 4 * d * d) - 0.02) < 0.001);
    EXPECT_TRUE(all_equal(layer.fc2_bias, d, 0.f));
  }
  EXPECT_TRUE(all_equal(weights.ln_f_weight(), d, 1.f) && all_equal(weights.ln_f_bias(), d, 0.f));
  const Weights again = engine::untrained_weights(config, 5);
  EXPECT_TRUE(std::equal(again.tok_emb(), again.tok_emb() + 100 * d, weights.tok_emb()));
}

}

int main() {
  test_parameter_count();
  test_tensor_order();
  test_move_keeps_the_tensors();
  test_with_window();
  test_rejects_invalid_configurations();
  test_load_files();
  test_trained_model();
  test_random_weights();
  test_untrained_weights();
  return test::finish("weights_test");
}
