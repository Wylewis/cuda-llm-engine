#include "src/engine/weights.h"

#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <utility>

namespace engine {

namespace {

constexpr char MAGIC[4] = {'T', 'L', 'L', 'M'};
constexpr std::uint32_t VERSION = 1;
constexpr std::size_t HEADER_BYTES =
    sizeof(MAGIC) + sizeof(std::uint32_t) + 7 * sizeof(std::int32_t);
// Muy por encima de la configuracion mas grande del enunciado (d_model 1024,
// contexto 2048): solo evita que una cabecera corrupta pida una cantidad absurda.
constexpr int MAX_DIMENSION = 1 << 16;
constexpr int MAX_LAYERS = 256;

std::string describe(const Config& config) {
  return "vocab_size " + std::to_string(config.vocab_size) + ", d_model " +
         std::to_string(config.d_model) + ", n_layers " + std::to_string(config.n_layers) +
         ", n_heads " + std::to_string(config.n_heads) + ", context " +
         std::to_string(config.context) + ", conv_width " + std::to_string(config.conv_width) +
         ", window " + std::to_string(config.window);
}

bool is_valid(const Config& config) {
  const auto in_range = [](int value, int limit) {
    return value >= 1 && value <= limit;
  };
  return in_range(config.vocab_size, MAX_DIMENSION) && in_range(config.d_model, MAX_DIMENSION) &&
         in_range(config.n_layers, MAX_LAYERS) && in_range(config.n_heads, config.d_model) &&
         config.d_model % config.n_heads == 0 && in_range(config.context, MAX_DIMENSION) &&
         in_range(config.conv_width, MAX_DIMENSION) && config.window >= 0;
}

std::size_t layer_parameter_count(const Config& config) {
  const std::size_t d = static_cast<std::size_t>(config.d_model);
  const std::size_t width = static_cast<std::size_t>(config.conv_width);
  return 2 * d                // ln1
         + d * width + d      // conv
         + 2 * d              // ln2
         + 3 * d * d + 3 * d  // qkv
         + d * d + d          // proj
         + 2 * d              // ln3
         + 4 * d * d + 4 * d  // fc1
         + 4 * d * d + d;     // fc2
}

}

std::size_t Weights::parameter_count(const Config& config) {
  const std::size_t d = static_cast<std::size_t>(config.d_model);
  const std::size_t embeddings = static_cast<std::size_t>(config.vocab_size) * d +
                                 static_cast<std::size_t>(config.context) * d;
  return embeddings + static_cast<std::size_t>(config.n_layers) * layer_parameter_count(config) +
         2 * d;
}

Weights::Weights(const Config& config, std::vector<float> values)
    : config_(config), values_(std::move(values)) {
  if (!is_valid(config_)) {
    throw std::invalid_argument("la configuracion del modelo no es valida: " + describe(config_));
  }
  if (values_.size() != parameter_count(config_)) {
    throw std::invalid_argument("el modelo necesita " + std::to_string(parameter_count(config_)) +
                                " valores y se recibieron " + std::to_string(values_.size()));
  }

  const std::size_t d = static_cast<std::size_t>(config_.d_model);
  const float* next = values_.data();
  const auto take = [&next](std::size_t count) {
    const float* tensor = next;
    next += count;
    return tensor;
  };

  tok_emb_ = take(static_cast<std::size_t>(config_.vocab_size) * d);
  pos_emb_ = take(static_cast<std::size_t>(config_.context) * d);
  layers_.resize(static_cast<std::size_t>(config_.n_layers));
  for (LayerWeights& layer : layers_) {
    layer.ln1_weight = take(d);
    layer.ln1_bias = take(d);
    layer.conv_weight = take(d * static_cast<std::size_t>(config_.conv_width));
    layer.conv_bias = take(d);
    layer.ln2_weight = take(d);
    layer.ln2_bias = take(d);
    layer.qkv_weight = take(3 * d * d);
    layer.qkv_bias = take(3 * d);
    layer.proj_weight = take(d * d);
    layer.proj_bias = take(d);
    layer.ln3_weight = take(d);
    layer.ln3_bias = take(d);
    layer.fc1_weight = take(4 * d * d);
    layer.fc1_bias = take(4 * d);
    layer.fc2_weight = take(4 * d * d);
    layer.fc2_bias = take(d);
  }
  ln_f_weight_ = take(d);
  ln_f_bias_ = take(d);
}

Weights Weights::with_window(int window) const {
  Config config = config_;
  config.window = window;
  return Weights(config, values_);
}

Weights Weights::load(const std::string& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) {
    throw std::runtime_error("no se pudo abrir " + path);
  }
  const std::size_t size = static_cast<std::size_t>(file.tellg());
  if (size < HEADER_BYTES) {
    throw std::runtime_error(path + " es mas corto que la cabecera de un archivo de pesos");
  }
  file.seekg(0);

  char header[HEADER_BYTES];
  file.read(header, HEADER_BYTES);
  std::uint32_t version = 0;
  std::int32_t fields[7];
  std::memcpy(&version, header + sizeof(MAGIC), sizeof version);
  std::memcpy(fields, header + sizeof(MAGIC) + sizeof version, sizeof fields);
  // El archivo es little-endian. En una maquina big-endian la version se leeria
  // al reves y este chequeo falla en vez de devolver pesos sin sentido.
  if (std::memcmp(header, MAGIC, sizeof(MAGIC)) != 0 || version != VERSION) {
    throw std::runtime_error(path + " no es un archivo de pesos TLLM version 1");
  }

  Config config;
  config.vocab_size = fields[0];
  config.d_model = fields[1];
  config.n_layers = fields[2];
  config.n_heads = fields[3];
  config.context = fields[4];
  config.conv_width = fields[5];
  config.window = fields[6];
  if (!is_valid(config)) {
    throw std::runtime_error(path +
                             " tiene una configuracion que no es valida: " + describe(config));
  }

  const std::size_t count = parameter_count(config);
  if (size != HEADER_BYTES + count * sizeof(float)) {
    throw std::runtime_error(path + " mide " + std::to_string(size) +
                             " bytes y su configuracion pide " +
                             std::to_string(HEADER_BYTES + count * sizeof(float)));
  }
  std::vector<float> values(count);
  file.read(reinterpret_cast<char*>(values.data()),
            static_cast<std::streamsize>(count * sizeof(float)));
  if (!file) {
    throw std::runtime_error("no se pudo leer " + path);
  }
  return Weights(config, std::move(values));
}

Weights random_weights(const Config& config, std::uint32_t seed) {
  if (!is_valid(config)) {
    throw std::invalid_argument("la configuracion del modelo no es valida: " + describe(config));
  }
  std::vector<float> values(Weights::parameter_count(config));
  std::uint32_t state = seed;
  for (float& value : values) {
    state = state * 1664525u + 1013904223u;
    // Los 24 bits altos, llevados a [-0.25, 0.25).
    value = (static_cast<float>(state >> 8) / 16777216.0f - 0.5f) * 0.5f;
  }
  return Weights(config, std::move(values));
}

Weights untrained_weights(const Config& config, std::uint32_t seed) {
  if (!is_valid(config)) {
    throw std::invalid_argument("la configuracion del modelo no es valida: " + describe(config));
  }
  std::vector<float> values;
  values.reserve(Weights::parameter_count(config));
  std::uint32_t state = seed;
  // Uniforme: con el mismo desvio alcanza, y no depende de la biblioteca.
  const auto random = [&](std::size_t count, float deviation) {
    const float limit = deviation * std::sqrt(3.f);
    for (std::size_t i = 0; i < count; ++i) {
      state = state * 1664525u + 1013904223u;
      values.push_back((static_cast<float>(state >> 8) / 8388608.0f - 1.f) * limit);
    }
  };
  const auto constant = [&](std::size_t count, float value) {
    values.insert(values.end(), count, value);
  };
  const std::size_t d = static_cast<std::size_t>(config.d_model);
  const std::size_t width = static_cast<std::size_t>(config.conv_width);
  const auto layer_norm = [&] {
    constant(d, 1.f);
    constant(d, 0.f);
  };
  const auto linear = [&](std::size_t in, std::size_t out) {
    random(out * in, 0.02f);
    constant(out, 0.f);
  };
  random(static_cast<std::size_t>(config.vocab_size) * d, 0.02f);
  random(static_cast<std::size_t>(config.context) * d, 0.02f);
  for (int layer = 0; layer < config.n_layers; ++layer) {
    layer_norm();
    random(d * width, 1.f / std::sqrt(static_cast<float>(config.conv_width)));
    constant(d, 0.f);
    layer_norm();
    linear(d, 3 * d);
    linear(d, d);
    layer_norm();
    linear(d, 4 * d);
    linear(4 * d, d);
  }
  layer_norm();
  return Weights(config, std::move(values));
}

}
