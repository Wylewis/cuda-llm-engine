#include "src/engine/cpu_engine.h"

#include <stdexcept>
#include <string>

#include "src/engine/cpu_kernels.h"

namespace engine {

CpuEngine::CpuEngine(const Weights& weights, LinearKernel linear)
    : weights_(weights), linear_(linear) {
  const Config& config = weights_.config();
  transposed_.resize(static_cast<std::size_t>(config.n_layers));
  if (linear_ != LinearKernel::Fast) {
    return;
  }
  const int d = config.d_model;
  const auto transposed = [](const float* matrix, int rows, int cols) {
    std::vector<float> result(static_cast<std::size_t>(rows) * cols);
    cpu::transpose(matrix, result.data(), rows, cols);
    return result;
  };
  for (int index = 0; index < config.n_layers; ++index) {
    const LayerWeights& layer = weights_.layer(index);
    Transposed& copy = transposed_[static_cast<std::size_t>(index)];
    copy.qkv = transposed(layer.qkv_weight, 3 * d, d);
    copy.proj = transposed(layer.proj_weight, d, d);
    copy.fc1 = transposed(layer.fc1_weight, 4 * d, d);
    copy.fc2 = transposed(layer.fc2_weight, d, 4 * d);
  }
  tok_emb_transposed_ = transposed(weights_.tok_emb(), config.vocab_size, d);
}

void CpuEngine::linear(const float* x,
                       const float* weight,
                       const std::vector<float>& transposed,
                       const float* bias,
                       float* y,
                       int rows,
                       int in,
                       int out) const {
  if (linear_ == LinearKernel::Fast) {
    cpu::linear_axpy_blocked(x, transposed.data(), bias, y, rows, in, out);
  } else {
    cpu::linear(x, weight, bias, y, rows, in, out);
  }
}

Cache CpuEngine::new_cache() const {
  const Config& config = weights_.config();
  const std::size_t layers = static_cast<std::size_t>(config.n_layers);
  const std::size_t kv_size = static_cast<std::size_t>(config.context) * config.d_model;
  const std::size_t history_size = static_cast<std::size_t>(config.conv_width - 1) * config.d_model;
  Cache cache;
  cache.keys.assign(layers, std::vector<float>(kv_size, 0.f));
  cache.values.assign(layers, std::vector<float>(kv_size, 0.f));
  cache.conv_history.assign(layers, std::vector<float>(history_size, 0.f));
  return cache;
}

std::vector<float> CpuEngine::forward(const Token* tokens, int count) const {
  Cache cache = new_cache();
  return run(tokens, count, cache, true);
}

std::vector<float> CpuEngine::prefill(const Token* tokens, int count, Cache& cache) const {
  return run(tokens, count, cache, false);
}

std::vector<float> CpuEngine::decode_step(Token token, Cache& cache) const {
  return run(&token, 1, cache, false);
}

std::vector<Token> CpuEngine::generate_greedy(const Token* tokens, int count, int max_new) const {
  const Config& config = weights_.config();
  Cache cache = new_cache();
  std::vector<float> logits = prefill(tokens, count, cache);
  std::vector<Token> generated;
  for (int i = 0; i < max_new; ++i) {
    const Token token = static_cast<Token>(cpu::argmax(logits.data(), config.vocab_size));
    generated.push_back(token);
    if (cache.pos >= config.context) {
      break;
    }
    logits = decode_step(token, cache);
  }
  return generated;
}

// El calculo del modelo para `count` posiciones nuevas. El forward completo, el
// prefill y el paso de decode son este mismo codigo: cambia cuantas posiciones
// entran de una vez y cuantas ya estaban en la cache.
std::vector<float> CpuEngine::run(const Token* tokens,
                                  int count,
                                  Cache& cache,
                                  bool all_logits) const {
  const Config& config = weights_.config();
  if (count <= 0) {
    throw std::invalid_argument("hace falta al menos un token");
  }
  if (cache.pos + count > config.context) {
    throw std::length_error("la secuencia tendria " + std::to_string(cache.pos + count) +
                            " tokens y el contexto es de " + std::to_string(config.context));
  }
  for (int i = 0; i < count; ++i) {
    if (tokens[i] >= config.vocab_size) {
      throw std::invalid_argument("el token " + std::to_string(tokens[i]) +
                                  " no esta en el vocabulario de " +
                                  std::to_string(config.vocab_size));
    }
  }

  const int d = config.d_model;
  const int first_pos = cache.pos;
  const std::size_t cells = static_cast<std::size_t>(count) * d;
  std::vector<float> x(cells);
  std::vector<float> normed(cells);
  std::vector<float> branch(cells);
  std::vector<float> mixed(cells);
  std::vector<float> qkv(3 * cells);
  std::vector<float> hidden(4 * cells);

  cpu::embed(tokens, first_pos, weights_.tok_emb(), weights_.pos_emb(), x.data(), count, d);
  for (int index = 0; index < config.n_layers; ++index) {
    const LayerWeights& layer = weights_.layer(index);
    const std::size_t slot = static_cast<std::size_t>(index);
    const Transposed& transposed = transposed_[slot];
    float* keys = cache.keys[slot].data();
    float* values = cache.values[slot].data();
    float* history = cache.conv_history[slot].data();

    cpu::layer_norm(x.data(), layer.ln1_weight, layer.ln1_bias, normed.data(), count, d);
    cpu::causal_conv(normed.data(),
                     history,
                     layer.conv_weight,
                     layer.conv_bias,
                     branch.data(),
                     count,
                     d,
                     config.conv_width);
    cpu::shift_history(history, normed.data(), count, d, config.conv_width);
    cpu::add(x.data(), branch.data(), cells);

    cpu::layer_norm(x.data(), layer.ln2_weight, layer.ln2_bias, normed.data(), count, d);
    linear(normed.data(),
           layer.qkv_weight,
           transposed.qkv,
           layer.qkv_bias,
           qkv.data(),
           count,
           d,
           3 * d);
    cpu::store_keys_values(qkv.data(),
                           keys,
                           values,
                           count,
                           first_pos,
                           config.n_heads,
                           config.head_dim(),
                           config.context);
    cpu::attention(qkv.data(),
                   3 * d,
                   keys,
                   values,
                   mixed.data(),
                   count,
                   first_pos,
                   config.n_heads,
                   config.head_dim(),
                   config.context,
                   config.window);
    linear(mixed.data(),
           layer.proj_weight,
           transposed.proj,
           layer.proj_bias,
           branch.data(),
           count,
           d,
           d);
    cpu::add(x.data(), branch.data(), cells);

    cpu::layer_norm(x.data(), layer.ln3_weight, layer.ln3_bias, normed.data(), count, d);
    linear(normed.data(),
           layer.fc1_weight,
           transposed.fc1,
           layer.fc1_bias,
           hidden.data(),
           count,
           d,
           4 * d);
    cpu::gelu(hidden.data(), 4 * cells);
    linear(hidden.data(),
           layer.fc2_weight,
           transposed.fc2,
           layer.fc2_bias,
           branch.data(),
           count,
           4 * d,
           d);
    cpu::add(x.data(), branch.data(), cells);
  }
  cache.pos = first_pos + count;

  // Sin all_logits solo hace falta la ultima posicion: se ahorran count - 1
  // productos contra la tabla de embeddings entera.
  const int rows = all_logits ? count : 1;
  const float* last = x.data() + static_cast<std::size_t>(count - rows) * d;
  cpu::layer_norm(last, weights_.ln_f_weight(), weights_.ln_f_bias(), normed.data(), rows, d);
  std::vector<float> logits(static_cast<std::size_t>(rows) * config.vocab_size);
  linear(normed.data(),
         weights_.tok_emb(),
         tok_emb_transposed_,
         nullptr,
         logits.data(),
         rows,
         d,
         config.vocab_size);
  return logits;
}

}
