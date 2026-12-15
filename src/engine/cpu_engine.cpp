#include "src/engine/cpu_engine.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "src/engine/cpu_kernels.h"
#include "src/engine/cpu_mt_kernels.h"

namespace engine {

namespace {

// Lo minimo que le tiene que tocar a cada hilo para que repartir una operacion
// valga la pena: el trabajo de unos 75 microsegundos. En la maquina donde se
// midio, repartir entre p hilos costo unos 22 + 15 p microsegundos, asi que con
// ese minimo repartir nunca pierde, y con menos partes de las que hay hilos
// queda cerca de lo mejor (docs/bitacora.md, entrada 10). Cada constante esta
// en la unidad de su operacion.
constexpr long LINEAR_PART_PRODUCTS = 750000;  // pesos por filas
constexpr int ATTENTION_PART_KEYS = 2048;      // claves, sumando las cabezas
constexpr int GELU_PART_VALUES = 16384;
constexpr int LAYER_NORM_PART_VALUES = 49152;

// La capa lineal trabaja de a 4 filas, y con menos de dos bloques no hay
// filas que repartir.
constexpr int ROW_BLOCK = 4;
// Una linea de cache, en float: lo menos que tiene sentido dar a un hilo.
constexpr int CACHE_LINE = 16;

int round_up(long value, int multiple) {
  return static_cast<int>((value + multiple - 1) / multiple) * multiple;
}

}

CpuEngine::CpuEngine(const Weights& weights, LinearKernel linear, int threads, Split split)
    : weights_(weights), linear_(linear), split_(split) {
  if (threads < 1) {
    throw std::invalid_argument("el motor necesita al menos un hilo");
  }
  if (threads > 1 && linear != LinearKernel::Fast) {
    throw std::invalid_argument("con varios hilos el motor usa LinearKernel::Fast");
  }
  if (threads > 1) {
    pool_ = std::make_unique<ThreadPool>(threads);
  }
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
  if (linear_ != LinearKernel::Fast) {
    cpu::linear(x, weight, bias, y, rows, in, out);
  } else if (pool_ == nullptr) {
    cpu::linear_axpy_blocked(x, transposed.data(), bias, y, rows, in, out);
  } else if (split_ == Split::Always && rows < 2 * ROW_BLOCK) {
    // Sin filas que repartir, lo unico que se puede repartir son las salidas.
    cpu_mt::linear_by_outputs(*pool_, x, transposed.data(), bias, y, rows, in, out, CACHE_LINE);
  } else {
    // Por filas: medido, rinde mas que por salidas (docs/bitacora.md, entrada 10).
    const long grain =
        split_ == Split::Always ? 1 : LINEAR_PART_PRODUCTS / (static_cast<long>(in) * out) + 1;
    cpu_mt::linear_by_rows(
        *pool_, x, transposed.data(), bias, y, rows, in, out, round_up(grain, ROW_BLOCK));
  }
}

void CpuEngine::layer_norm(
    const float* x, const float* weight, const float* bias, float* y, int rows, int width) const {
  if (pool_ == nullptr) {
    cpu::layer_norm(x, weight, bias, y, rows, width);
    return;
  }
  const int grain = split_ == Split::Always ? 1 : std::max(1, LAYER_NORM_PART_VALUES / width);
  cpu_mt::layer_norm(*pool_, x, weight, bias, y, rows, width, grain);
}

void CpuEngine::attention(const float* qkv,
                          const float* keys,
                          const float* values,
                          float* out,
                          int rows,
                          int first_pos) const {
  const Config& config = weights_.config();
  const int stride = 3 * config.d_model;
  if (pool_ == nullptr) {
    cpu::attention(qkv,
                   stride,
                   keys,
                   values,
                   out,
                   rows,
                   first_pos,
                   config.n_heads,
                   config.head_dim(),
                   config.context,
                   config.window);
    return;
  }
  // Cuantas claves atiende, en promedio, cada consulta de esta llamada.
  int keys_per_query = first_pos + (rows + 1) / 2;
  if (config.window > 0) {
    keys_per_query = std::min(keys_per_query, config.window);
  }
  const int grain = split_ == Split::Always ? 1 : std::max(1, ATTENTION_PART_KEYS / keys_per_query);
  cpu_mt::attention(*pool_,
                    qkv,
                    stride,
                    keys,
                    values,
                    out,
                    rows,
                    first_pos,
                    config.n_heads,
                    config.head_dim(),
                    config.context,
                    config.window,
                    grain);
}

void CpuEngine::gelu(float* x, std::size_t count) const {
  if (pool_ == nullptr) {
    cpu::gelu(x, count);
    return;
  }
  cpu_mt::gelu(*pool_, x, count, split_ == Split::Always ? CACHE_LINE : GELU_PART_VALUES);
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

    layer_norm(x.data(), layer.ln1_weight, layer.ln1_bias, normed.data(), count, d);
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

    layer_norm(x.data(), layer.ln2_weight, layer.ln2_bias, normed.data(), count, d);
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
    attention(qkv.data(), keys, values, mixed.data(), count, first_pos);
    linear(mixed.data(),
           layer.proj_weight,
           transposed.proj,
           layer.proj_bias,
           branch.data(),
           count,
           d,
           d);
    cpu::add(x.data(), branch.data(), cells);

    layer_norm(x.data(), layer.ln3_weight, layer.ln3_bias, normed.data(), count, d);
    linear(normed.data(),
           layer.fc1_weight,
           transposed.fc1,
           layer.fc1_bias,
           hidden.data(),
           count,
           d,
           4 * d);
    gelu(hidden.data(), 4 * cells);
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
  layer_norm(last, weights_.ln_f_weight(), weights_.ln_f_bias(), normed.data(), rows, d);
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
