#include "src/engine/gpu_engine.h"

#include <chrono>
#include <cstddef>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

#include "cuda_compat.h"
#include "src/engine/cpu_kernels.h"
#include "src/engine/gpu_batch_kernels.h"
#include "src/engine/gpu_buffer.h"
#include "src/engine/gpu_kernels.h"
#include "src/engine/gpu_opt_kernels.h"
#include "src/engine/gpu_sampling.h"
#include "src/engine/range.h"

namespace engine {

namespace {

using gpu::Buffer;

// Marca en la cola de la GPU el momento en que termina cada operacion. Con
// nvcc son eventos CUDA, que no hacen esperar al host. La emulacion no los
// tiene, pero sus lanzamientos son sincronos: alcanza con el reloj de la CPU.
class OpClock {
 public:
  OpClock() {
    mark(nullptr);
  }

  ~OpClock() {
#ifdef __CUDACC__
    for (const Mark& mark : marks_) {
      CHECK(cudaEventDestroy(mark.when));
    }
#endif
  }

  OpClock(const OpClock&) = delete;
  OpClock& operator=(const OpClock&) = delete;

  // Termino de encolarse `op`.
  void mark(const char* op) {
    Mark mark{op, {}};
#ifdef __CUDACC__
    CHECK(cudaEventCreate(&mark.when));
    CHECK(cudaEventRecord(mark.when));
#else
    mark.when = std::chrono::steady_clock::now();
#endif
    marks_.push_back(mark);
  }

  std::vector<OpTime> times() const {
    CHECK(cudaDeviceSynchronize());
    std::vector<OpTime> times;
    for (std::size_t i = 1; i < marks_.size(); ++i) {
      times.push_back({marks_[i].op, elapsed_us(marks_[i - 1].when, marks_[i].when)});
    }
    return times;
  }

 private:
#ifdef __CUDACC__
  using Moment = cudaEvent_t;

  static double elapsed_us(Moment from, Moment to) {
    float ms = 0.f;
    CHECK(cudaEventElapsedTime(&ms, from, to));
    return 1000.0 * static_cast<double>(ms);
  }
#else
  using Moment = std::chrono::steady_clock::time_point;

  static double elapsed_us(Moment from, Moment to) {
    return std::chrono::duration<double, std::micro>(to - from).count();
  }
#endif

  struct Mark {
    const char* op;
    Moment when;
  };

  std::vector<Mark> marks_;
};

// Los pesos de una capa en la GPU, con los nombres de LayerWeights.
struct DeviceLayer {
  Buffer<float> ln1_weight;
  Buffer<float> ln1_bias;
  Buffer<float> conv_weight;
  Buffer<float> conv_bias;
  Buffer<float> ln2_weight;
  Buffer<float> ln2_bias;
  Buffer<float> qkv_weight;
  Buffer<float> qkv_bias;
  Buffer<float> proj_weight;
  Buffer<float> proj_bias;
  Buffer<float> ln3_weight;
  Buffer<float> ln3_bias;
  Buffer<float> fc1_weight;
  Buffer<float> fc1_bias;
  Buffer<float> fc2_weight;
  Buffer<float> fc2_bias;

  DeviceLayer(const LayerWeights& layer, std::size_t d, std::size_t conv_width)
      : ln1_weight(layer.ln1_weight, d),
        ln1_bias(layer.ln1_bias, d),
        conv_weight(layer.conv_weight, d * conv_width),
        conv_bias(layer.conv_bias, d),
        ln2_weight(layer.ln2_weight, d),
        ln2_bias(layer.ln2_bias, d),
        qkv_weight(layer.qkv_weight, 3 * d * d),
        qkv_bias(layer.qkv_bias, 3 * d),
        proj_weight(layer.proj_weight, d * d),
        proj_bias(layer.proj_bias, d),
        ln3_weight(layer.ln3_weight, d),
        ln3_bias(layer.ln3_bias, d),
        fc1_weight(layer.fc1_weight, 4 * d * d),
        fc1_bias(layer.fc1_bias, 4 * d),
        fc2_weight(layer.fc2_weight, 4 * d * d),
        fc2_bias(layer.fc2_bias, d) {
  }
};

}

// Todo en un solo arreglo, capa tras capa: las claves, los valores, ambos de
// [n_heads][context][head_dim], y el historial de la convolucion.
struct GpuCache::Impl {
  std::size_t kv_size;
  std::size_t layer_size;
  Buffer<float> storage;
  int pos = 0;

  explicit Impl(const Config& config)
      : kv_size(static_cast<std::size_t>(config.context) * config.d_model),
        layer_size(2 * kv_size + static_cast<std::size_t>(config.conv_width - 1) * config.d_model),
        storage(layer_size * static_cast<std::size_t>(config.n_layers)) {
  }

  float* keys(std::size_t layer) const {
    return storage.data() + layer * layer_size;
  }

  float* values(std::size_t layer) const {
    return keys(layer) + kv_size;
  }

  float* history(std::size_t layer) const {
    return values(layer) + kv_size;
  }
};

GpuCache::GpuCache(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {
}

GpuCache::GpuCache(GpuCache&&) noexcept = default;
GpuCache& GpuCache::operator=(GpuCache&&) noexcept = default;
GpuCache::~GpuCache() = default;

int GpuCache::pos() const {
  return impl_->pos;
}

void GpuCache::rewind(int pos) {
  impl_->pos = pos;
}

std::size_t GpuCache::bytes(const Config& config) {
  const std::size_t per_layer =
      static_cast<std::size_t>(2 * config.context + config.conv_width - 1);
  return per_layer * static_cast<std::size_t>(config.d_model) *
         static_cast<std::size_t>(config.n_layers) * sizeof(float);
}

// Como elegir el proximo token al final de una pasada, y el que salio.
struct Choice {
  gpu::SampleRow with;
  Token token;
};

struct GpuEngine::Impl {
  Config config;
  GpuKernels kernels;

  Buffer<float> tok_emb;
  Buffer<float> pos_emb;
  std::vector<DeviceLayer> layers;
  Buffer<float> ln_f_weight;
  Buffer<float> ln_f_bias;

  // La secuencia de forward, que no se guarda.
  GpuCache::Impl scratch;
  // Las filas anteriores a la primera, que al empezar una secuencia son ceros.
  Buffer<float> no_history;

  // Los resultados intermedios, con lugar para `context` filas. Todas las capas
  // usan los mismos.
  Buffer<Token> tokens;
  Buffer<float> x;
  Buffer<float> normed;
  Buffer<float> branch;
  Buffer<float> mixed;
  Buffer<float> qkv;
  Buffer<float> scores;
  Buffer<float> hidden;
  Buffer<float> logits;

  // Las entradas de un paso de varias secuencias y los tokens que elige.
  Buffer<gpu::batch::Row> batch_rows;
  Buffer<gpu::SampleRow> batch_sampling;
  Buffer<Token> chosen;

  Impl(const Weights& weights, GpuKernels kernels)
      : config(weights.config()), kernels(kernels), scratch(config) {
    const std::size_t d = static_cast<std::size_t>(config.d_model);
    const std::size_t context = static_cast<std::size_t>(config.context);
    const std::size_t vocab = static_cast<std::size_t>(config.vocab_size);
    const std::size_t conv_width = static_cast<std::size_t>(config.conv_width);
    tok_emb = Buffer<float>(weights.tok_emb(), vocab * d);
    pos_emb = Buffer<float>(weights.pos_emb(), context * d);
    for (int index = 0; index < config.n_layers; ++index) {
      layers.emplace_back(weights.layer(index), d, conv_width);
    }
    ln_f_weight = Buffer<float>(weights.ln_f_weight(), d);
    ln_f_bias = Buffer<float>(weights.ln_f_bias(), d);
    const std::vector<float> zeros((conv_width - 1) * d, 0.f);
    no_history = Buffer<float>(zeros.data(), zeros.size());

    tokens = Buffer<Token>(context);
    x = Buffer<float>(context * d);
    normed = Buffer<float>(context * d);
    branch = Buffer<float>(context * d);
    mixed = Buffer<float>(context * d);
    qkv = Buffer<float>(3 * context * d);
    if (!kernels.attention) {
      // Solo la primera version guarda la matriz de puntajes, que con 2048
      // posiciones y 16 cabezas son 268 MB.
      scores = Buffer<float>(gpu::attention_scores_size(config.context, 0, config.n_heads));
    }
    hidden = Buffer<float>(4 * context * d);
    logits = Buffer<float>(context * vocab);
    batch_rows = Buffer<gpu::batch::Row>(context);
    batch_sampling = Buffer<gpu::SampleRow>(context);
    chosen = Buffer<Token>(context);
  }

  // El calculo del modelo para `count` posiciones nuevas, paso por paso como
  // CpuEngine::run. Con `clock`, marca el final de cada operacion.
  std::vector<float> run(const Token* host_tokens,
                         int count,
                         GpuCache::Impl& cache,
                         bool all_logits,
                         OpClock* clock,
                         Choice* choose = nullptr) {
    check_sequence(config, host_tokens, count, cache.pos);
    const auto done = [clock](const char* op) {
      if (clock != nullptr) {
        clock->mark(op);
      }
    };
    using gpu::opt::Finish;
    // Una capa lineal y lo que se hace con su salida: guardarla, aplicarle la
    // GELU o sumarla a `output`. Si el kernel no hace las dos cosas juntas, la
    // segunda va en otro.
    const auto linear = [&](const char* op,
                            const float* input,
                            const float* weight,
                            const float* bias,
                            float* output,
                            int rows,
                            int in,
                            int out,
                            Finish finish) {
      const bool together = kernels.linear && kernels.fused;
      const std::size_t size = static_cast<std::size_t>(rows) * out;
      float* target = finish == Finish::Add && !together ? branch.data() : output;
      if (kernels.linear) {
        gpu::opt::linear(
            input, weight, bias, target, rows, in, out, together ? finish : Finish::Write);
      } else {
        gpu::linear(input, weight, bias, target, rows, in, out);
      }
      done(op);
      if (!together && finish == Finish::Gelu) {
        gpu::gelu(output, output, size);
        done("gelu");
      } else if (!together && finish == Finish::Add) {
        gpu::add(output, target, size);
        done("add");
      }
    };
    const auto layer_norm = kernels.layer_norm ? gpu::opt::layer_norm : gpu::layer_norm;
    const int d = config.d_model;
    const int first_pos = cache.pos;
    const std::size_t cells = static_cast<std::size_t>(count) * d;

    tokens.upload(host_tokens, static_cast<std::size_t>(count));
    done("upload_tokens");
    gpu::embed(tokens.data(), first_pos, tok_emb.data(), pos_emb.data(), x.data(), count, d);
    done("embed");
    for (int index = 0; index < config.n_layers; ++index) {
      const std::size_t slot = static_cast<std::size_t>(index);
      const DeviceLayer& layer = layers[slot];
      float* keys = cache.keys(slot);
      float* values = cache.values(slot);
      // Al empezar una secuencia no hay filas anteriores, aunque el arreglo
      // tenga las de otra.
      const float* previous = first_pos == 0 ? no_history.data() : cache.history(slot);

      layer_norm(x.data(), layer.ln1_weight.data(), layer.ln1_bias.data(), normed.data(), count, d);
      done("layer_norm");
      if (kernels.fused) {
        gpu::opt::causal_conv_add(normed.data(),
                                  previous,
                                  layer.conv_weight.data(),
                                  layer.conv_bias.data(),
                                  x.data(),
                                  count,
                                  d,
                                  config.conv_width);
        done("causal_conv");
      } else {
        gpu::causal_conv(normed.data(),
                         previous,
                         layer.conv_weight.data(),
                         layer.conv_bias.data(),
                         branch.data(),
                         count,
                         d,
                         config.conv_width);
        done("causal_conv");
      }
      gpu::shift_history(previous, normed.data(), cache.history(slot), count, d, config.conv_width);
      done("shift_history");
      if (!kernels.fused) {
        gpu::add(x.data(), branch.data(), cells);
        done("add");
      }

      layer_norm(x.data(), layer.ln2_weight.data(), layer.ln2_bias.data(), normed.data(), count, d);
      done("layer_norm");
      linear("linear_qkv",
             normed.data(),
             layer.qkv_weight.data(),
             layer.qkv_bias.data(),
             qkv.data(),
             count,
             d,
             3 * d,
             Finish::Write);
      gpu::store_keys_values(qkv.data(),
                             keys,
                             values,
                             count,
                             first_pos,
                             config.n_heads,
                             config.head_dim(),
                             config.context);
      done("store_kv");
      if (kernels.attention) {
        gpu::opt::attention(qkv.data(),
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
        done("attention");
      } else {
        gpu::attention_scores(qkv.data(),
                              3 * d,
                              keys,
                              scores.data(),
                              count,
                              first_pos,
                              config.n_heads,
                              config.head_dim(),
                              config.context,
                              config.window);
        done("attention_scores");
        gpu::attention_softmax(scores.data(), count, first_pos, config.n_heads, config.window);
        done("attention_softmax");
        gpu::attention_mix(scores.data(),
                           values,
                           mixed.data(),
                           count,
                           first_pos,
                           config.n_heads,
                           config.head_dim(),
                           config.context,
                           config.window);
        done("attention_mix");
      }
      linear("linear_proj",
             mixed.data(),
             layer.proj_weight.data(),
             layer.proj_bias.data(),
             x.data(),
             count,
             d,
             d,
             Finish::Add);

      layer_norm(x.data(), layer.ln3_weight.data(), layer.ln3_bias.data(), normed.data(), count, d);
      done("layer_norm");
      linear("linear_fc1",
             normed.data(),
             layer.fc1_weight.data(),
             layer.fc1_bias.data(),
             hidden.data(),
             count,
             d,
             4 * d,
             Finish::Gelu);
      linear("linear_fc2",
             hidden.data(),
             layer.fc2_weight.data(),
             layer.fc2_bias.data(),
             x.data(),
             count,
             4 * d,
             d,
             Finish::Add);
    }

    cache.pos = first_pos + count;

    // Sin all_logits solo hace falta la ultima posicion.
    const int rows = all_logits ? count : 1;
    const float* last = x.data() + static_cast<std::size_t>(count - rows) * d;
    layer_norm(last, ln_f_weight.data(), ln_f_bias.data(), normed.data(), rows, d);
    done("layer_norm");
    linear("linear_logits",
           normed.data(),
           tok_emb.data(),
           nullptr,
           logits.data(),
           rows,
           d,
           config.vocab_size,
           Finish::Write);
    std::vector<float> result;
    if (choose == nullptr) {
      result.resize(static_cast<std::size_t>(rows) * config.vocab_size);
      logits.download(result.data(), result.size());
      done("download_logits");
      return result;
    }
    // Los logits se quedan en la GPU y baja solo el token elegido.
    {
      const Range range("sample");
      batch_sampling.upload(&choose->with, 1);
      gpu::sample(logits.data(), batch_sampling.data(), chosen.data(), 1, config.vocab_size);
    }
    done("sampling");
    chosen.download(&choose->token, 1);
    done("download_token");
    return result;
  }

  // El paso de decode de varias secuencias. Son los mismos calculos que `run`
  // con una posicion nueva, con cada fila en el cache de su secuencia.
  std::vector<Token> run_batch(const std::vector<BatchEntry>& entries,
                               std::vector<float>* host_logits) {
    using gpu::opt::Finish;
    const int count = static_cast<int>(entries.size());
    if (count == 0 || count > config.context) {
      throw std::invalid_argument("un paso admite entre 1 y " + std::to_string(config.context) +
                                  " secuencias");
    }
    std::vector<gpu::batch::Row> rows;
    std::vector<gpu::SampleRow> sampling;
    std::set<const GpuCache::Impl*> seen;
    for (const BatchEntry& entry : entries) {
      const GpuCache::Impl& cache = *entry.cache->impl_;
      check_sequence(config, &entry.token, 1, cache.pos);
      check_sampling(entry.sampling);
      if (!seen.insert(&cache).second) {
        throw std::invalid_argument("dos entradas del paso usan el mismo cache");
      }
      rows.push_back({cache.storage.data(), cache.pos, entry.token});
      sampling.push_back({entry.sampling, entry.u});
    }
    const gpu::batch::CacheLayout layout = {scratch.kv_size, scratch.layer_size};
    const int d = config.d_model;
    batch_rows.upload(rows.data(), rows.size());
    batch_sampling.upload(sampling.data(), sampling.size());
    const gpu::batch::Row* device_rows = batch_rows.data();
    gpu::batch::embed(device_rows, tok_emb.data(), pos_emb.data(), x.data(), count, d);
    for (int index = 0; index < config.n_layers; ++index) {
      const DeviceLayer& layer = layers[static_cast<std::size_t>(index)];
      gpu::opt::layer_norm(
          x.data(), layer.ln1_weight.data(), layer.ln1_bias.data(), normed.data(), count, d);
      gpu::batch::causal_conv_add(device_rows,
                                  layout,
                                  index,
                                  normed.data(),
                                  layer.conv_weight.data(),
                                  layer.conv_bias.data(),
                                  x.data(),
                                  count,
                                  d,
                                  config.conv_width);
      gpu::opt::layer_norm(
          x.data(), layer.ln2_weight.data(), layer.ln2_bias.data(), normed.data(), count, d);
      gpu::opt::linear(normed.data(),
                       layer.qkv_weight.data(),
                       layer.qkv_bias.data(),
                       qkv.data(),
                       count,
                       d,
                       3 * d);
      gpu::batch::store_keys_values(device_rows,
                                    layout,
                                    index,
                                    qkv.data(),
                                    count,
                                    config.n_heads,
                                    config.head_dim(),
                                    config.context);
      gpu::batch::attention(device_rows,
                            layout,
                            index,
                            qkv.data(),
                            3 * d,
                            mixed.data(),
                            count,
                            config.n_heads,
                            config.head_dim(),
                            config.context,
                            config.window);
      gpu::opt::linear(mixed.data(),
                       layer.proj_weight.data(),
                       layer.proj_bias.data(),
                       x.data(),
                       count,
                       d,
                       d,
                       Finish::Add);
      gpu::opt::layer_norm(
          x.data(), layer.ln3_weight.data(), layer.ln3_bias.data(), normed.data(), count, d);
      gpu::opt::linear(normed.data(),
                       layer.fc1_weight.data(),
                       layer.fc1_bias.data(),
                       hidden.data(),
                       count,
                       d,
                       4 * d,
                       Finish::Gelu);
      gpu::opt::linear(hidden.data(),
                       layer.fc2_weight.data(),
                       layer.fc2_bias.data(),
                       x.data(),
                       count,
                       4 * d,
                       d,
                       Finish::Add);
    }
    gpu::opt::layer_norm(x.data(), ln_f_weight.data(), ln_f_bias.data(), normed.data(), count, d);
    gpu::opt::linear(
        normed.data(), tok_emb.data(), nullptr, logits.data(), count, d, config.vocab_size);
    {
      const Range range("sample");
      gpu::sample(logits.data(), batch_sampling.data(), chosen.data(), count, config.vocab_size);
    }
    std::vector<Token> next(entries.size());
    chosen.download(next.data(), next.size());
    if (host_logits != nullptr) {
      host_logits->resize(entries.size() * static_cast<std::size_t>(config.vocab_size));
      logits.download(host_logits->data(), host_logits->size());
    }
    for (const BatchEntry& entry : entries) {
      ++entry.cache->impl_->pos;
    }
    return next;
  }
};

GpuEngine::GpuEngine(const Weights& weights, GpuKernels kernels)
    : impl_(std::make_unique<Impl>(weights, kernels)) {
}

GpuEngine::~GpuEngine() = default;

const Config& GpuEngine::config() const {
  return impl_->config;
}

GpuCache GpuEngine::new_cache() const {
  return GpuCache(std::make_unique<GpuCache::Impl>(impl_->config));
}

std::vector<float> GpuEngine::forward(const Token* tokens, int count) {
  impl_->scratch.pos = 0;
  return impl_->run(tokens, count, impl_->scratch, true, nullptr);
}

std::vector<float> GpuEngine::prefill(const Token* tokens, int count, GpuCache& cache) {
  const Range range("prefill");
  return impl_->run(tokens, count, *cache.impl_, false, nullptr);
}

std::vector<float> GpuEngine::decode_step(Token token, GpuCache& cache) {
  const Range range("decode");
  return impl_->run(&token, 1, *cache.impl_, false, nullptr);
}

Token GpuEngine::prefill_and_choose(
    const Token* tokens, int count, GpuCache& cache, const Sampling& sampling, float u) {
  check_sampling(sampling);
  const Range range("prefill");
  Choice choice = {{sampling, u}, 0};
  impl_->run(tokens, count, *cache.impl_, false, nullptr, &choice);
  return choice.token;
}

std::vector<Token> GpuEngine::decode_batch(const std::vector<BatchEntry>& entries,
                                           std::vector<float>* logits) {
  const Range range("decode");
  return impl_->run_batch(entries, logits);
}

int GpuEngine::max_batch() const {
  return impl_->config.context;
}

std::vector<Token> GpuEngine::generate_greedy(const Token* tokens, int count, int max_new) {
  const Config& config = impl_->config;
  GpuCache cache = new_cache();
  std::vector<float> logits = prefill(tokens, count, cache);
  std::vector<Token> generated;
  for (int i = 0; i < max_new; ++i) {
    const Token token = static_cast<Token>(cpu::argmax(logits.data(), config.vocab_size));
    generated.push_back(token);
    if (cache.pos() >= config.context) {
      break;
    }
    logits = decode_step(token, cache);
  }
  return generated;
}

std::vector<OpTime> GpuEngine::profile(const Token* tokens, int count, GpuCache& cache) {
  OpClock clock;
  impl_->run(tokens, count, *cache.impl_, false, &clock);
  return clock.times();
}

}
