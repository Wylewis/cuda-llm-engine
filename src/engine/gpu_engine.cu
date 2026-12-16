#include "src/engine/gpu_engine.h"

#include <chrono>
#include <cstddef>

#include "cuda_compat.h"
#include "src/engine/gpu_buffer.h"
#include "src/engine/gpu_kernels.h"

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

struct GpuEngine::Impl {
  Config config;

  Buffer<float> tok_emb;
  Buffer<float> pos_emb;
  std::vector<DeviceLayer> layers;
  Buffer<float> ln_f_weight;
  Buffer<float> ln_f_bias;

  // Por capa, las claves y los valores: [n_heads][context][head_dim].
  std::vector<Buffer<float>> keys;
  std::vector<Buffer<float>> values;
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

  explicit Impl(const Weights& weights) : config(weights.config()) {
    const std::size_t d = static_cast<std::size_t>(config.d_model);
    const std::size_t context = static_cast<std::size_t>(config.context);
    const std::size_t vocab = static_cast<std::size_t>(config.vocab_size);
    const std::size_t conv_width = static_cast<std::size_t>(config.conv_width);
    tok_emb = Buffer<float>(weights.tok_emb(), vocab * d);
    pos_emb = Buffer<float>(weights.pos_emb(), context * d);
    for (int index = 0; index < config.n_layers; ++index) {
      layers.emplace_back(weights.layer(index), d, conv_width);
      keys.emplace_back(context * d);
      values.emplace_back(context * d);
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
    scores = Buffer<float>(gpu::attention_scores_size(config.context, 0, config.n_heads));
    hidden = Buffer<float>(4 * context * d);
    logits = Buffer<float>(context * vocab);
  }

  // El calculo del modelo para una secuencia de `count` tokens, paso por paso
  // como CpuEngine::run. Con `clock`, marca el final de cada operacion.
  std::vector<float> run(const Token* host_tokens, int count, bool all_logits, OpClock* clock) {
    const auto done = [clock](const char* op) {
      if (clock != nullptr) {
        clock->mark(op);
      }
    };
    const int d = config.d_model;
    const std::size_t cells = static_cast<std::size_t>(count) * d;

    tokens.upload(host_tokens, static_cast<std::size_t>(count));
    done("upload_tokens");
    gpu::embed(tokens.data(), 0, tok_emb.data(), pos_emb.data(), x.data(), count, d);
    done("embed");
    for (int index = 0; index < config.n_layers; ++index) {
      const std::size_t slot = static_cast<std::size_t>(index);
      const DeviceLayer& layer = layers[slot];

      gpu::layer_norm(
          x.data(), layer.ln1_weight.data(), layer.ln1_bias.data(), normed.data(), count, d);
      done("layer_norm");
      gpu::causal_conv(normed.data(),
                       no_history.data(),
                       layer.conv_weight.data(),
                       layer.conv_bias.data(),
                       branch.data(),
                       count,
                       d,
                       config.conv_width);
      done("causal_conv");
      gpu::add(x.data(), branch.data(), cells);
      done("add");

      gpu::layer_norm(
          x.data(), layer.ln2_weight.data(), layer.ln2_bias.data(), normed.data(), count, d);
      done("layer_norm");
      gpu::linear(normed.data(),
                  layer.qkv_weight.data(),
                  layer.qkv_bias.data(),
                  qkv.data(),
                  count,
                  d,
                  3 * d);
      done("linear_qkv");
      gpu::store_keys_values(qkv.data(),
                             keys[slot].data(),
                             values[slot].data(),
                             count,
                             0,
                             config.n_heads,
                             config.head_dim(),
                             config.context);
      done("store_kv");
      gpu::attention_scores(qkv.data(),
                            3 * d,
                            keys[slot].data(),
                            scores.data(),
                            count,
                            0,
                            config.n_heads,
                            config.head_dim(),
                            config.context,
                            config.window);
      done("attention_scores");
      gpu::attention_softmax(scores.data(), count, 0, config.n_heads, config.window);
      done("attention_softmax");
      gpu::attention_mix(scores.data(),
                         values[slot].data(),
                         mixed.data(),
                         count,
                         0,
                         config.n_heads,
                         config.head_dim(),
                         config.context,
                         config.window);
      done("attention_mix");
      gpu::linear(mixed.data(),
                  layer.proj_weight.data(),
                  layer.proj_bias.data(),
                  branch.data(),
                  count,
                  d,
                  d);
      done("linear_proj");
      gpu::add(x.data(), branch.data(), cells);
      done("add");

      gpu::layer_norm(
          x.data(), layer.ln3_weight.data(), layer.ln3_bias.data(), normed.data(), count, d);
      done("layer_norm");
      gpu::linear(normed.data(),
                  layer.fc1_weight.data(),
                  layer.fc1_bias.data(),
                  hidden.data(),
                  count,
                  d,
                  4 * d);
      done("linear_fc1");
      gpu::gelu(hidden.data(), hidden.data(), 4 * cells);
      done("gelu");
      gpu::linear(hidden.data(),
                  layer.fc2_weight.data(),
                  layer.fc2_bias.data(),
                  branch.data(),
                  count,
                  4 * d,
                  d);
      done("linear_fc2");
      gpu::add(x.data(), branch.data(), cells);
      done("add");
    }

    // Sin all_logits solo hace falta la ultima posicion.
    const int rows = all_logits ? count : 1;
    const float* last = x.data() + static_cast<std::size_t>(count - rows) * d;
    gpu::layer_norm(last, ln_f_weight.data(), ln_f_bias.data(), normed.data(), rows, d);
    done("layer_norm");
    gpu::linear(normed.data(), tok_emb.data(), nullptr, logits.data(), rows, d, config.vocab_size);
    done("linear_logits");
    std::vector<float> result(static_cast<std::size_t>(rows) * config.vocab_size);
    logits.download(result.data(), result.size());
    done("download_logits");
    return result;
  }
};

GpuEngine::GpuEngine(const Weights& weights) : impl_(std::make_unique<Impl>(weights)) {
}

GpuEngine::~GpuEngine() = default;

const Config& GpuEngine::config() const {
  return impl_->config;
}

std::vector<float> GpuEngine::forward(const Token* tokens, int count) {
  check_sequence(impl_->config, tokens, count, 0);
  return impl_->run(tokens, count, true, nullptr);
}

std::vector<float> GpuEngine::prefill(const Token* tokens, int count) {
  check_sequence(impl_->config, tokens, count, 0);
  return impl_->run(tokens, count, false, nullptr);
}

std::vector<OpTime> GpuEngine::profile_prefill(const Token* tokens, int count) {
  check_sequence(impl_->config, tokens, count, 0);
  OpClock clock;
  impl_->run(tokens, count, false, &clock);
  return clock.times();
}

}
