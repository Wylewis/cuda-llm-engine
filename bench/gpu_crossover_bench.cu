// Desde cuantas filas le gana a la CPU cada kernel que usa hoy el motor de GPU:
// solo el kernel, con los datos ya en la tarjeta, y de extremo a extremo, subiendo
// lo que recibe y bajando lo que calcula. Los pesos estan siempre en la tarjeta.
//
// Las formas son las del modelo entrenado y las del mas grande. Los valores son al
// azar: cuanto tarda cada operacion no depende de ellos.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "cuda_compat.h"
#include "bench/engine_model.h"
#include "bench/gpu_accuracy.h"
#include "bench/gpu_clock.h"
#include "bench/harness.h"
#include "src/engine/cpu_kernels.h"
#include "src/engine/cpu_mt_kernels.h"
#include "src/engine/gpu_buffer.h"
#include "src/engine/gpu_kernels.h"
#include "src/engine/gpu_opt_kernels.h"
#include "src/engine/thread_pool.h"

namespace {

namespace cpu = engine::cpu;
namespace cpu_mt = engine::cpu_mt;
namespace gpu = engine::gpu;
using engine::ThreadPool;
using engine::Token;
using gpu::Buffer;
using gpu::opt::Finish;

constexpr int CONV_WIDTH = 4;
constexpr int MOST_FOR_ONE_THREAD = 256;

struct Shape {
  int width;
  int n_heads;
  int vocab;
  std::vector<int> rows;
};

// Una operacion con un arreglo de salida comun. Cada funcion trabaja sobre las
// primeras `rows` filas.
struct Operation {
  std::string name;
  int out_width;
  // Con un pool la reparte entre sus hilos, si tiene esa forma.
  std::function<void(ThreadPool* pool, int rows)> on_cpu;
  std::function<void(int rows)> on_gpu;
  std::function<void(int rows)> upload;
  bool parallel = true;
  // Suma su resultado a lo que ya hay en la salida, que tambien tiene que subir.
  bool adds = false;
};

std::vector<float> random_values(std::size_t count, float scale) {
  static std::uint32_t state = 26;
  std::vector<float> values(count);
  for (float& value : values) {
    state = state * 1664525u + 1013904223u;
    value = scale * (static_cast<float>(state >> 8) / 8388608.0f - 1.0f);
  }
  return values;
}

// Un arreglo del host y su copia en la tarjeta.
struct Data {
  std::vector<float> host;
  Buffer<float> device;

  explicit Data(std::size_t count, float scale = 1.f)
      : host(random_values(count, scale)), device(host.data(), count) {
  }

  void upload(std::size_t count) {
    device.upload(host.data(), count);
  }
};

// Los pesos de una capa lineal, con la matriz traspuesta que usa la CPU.
struct Weights {
  int in;
  int out;
  Data matrix;
  Data bias;
  std::vector<float> transposed;

  Weights(int in, int out)
      : in(in),
        out(out),
        matrix(static_cast<std::size_t>(in) * out, 0.05f),
        bias(static_cast<std::size_t>(out)),
        transposed(static_cast<std::size_t>(in) * out) {
    cpu::transpose(matrix.host.data(), transposed.data(), out, in);
  }
};

class Crossover {
 public:
  Crossover(const bench::Options& options,
            bench::Report& report,
            const std::vector<std::unique_ptr<ThreadPool>>& pools)
      : options_(options), report_(report), pools_(pools) {
  }

  void measure(const Shape& shape) {
    const int d = shape.width;
    const int heads = shape.n_heads;
    const int head_dim = d / heads;
    const int most = shape.rows.back();
    const std::size_t cells = static_cast<std::size_t>(most) * d;
    const std::vector<Token> tokens = bench::sample_tokens(most, shape.vocab, 7);
    Buffer<Token> device_tokens(tokens.size());
    Data tok_emb(static_cast<std::size_t>(shape.vocab) * d);
    Data pos_emb(cells);
    Data norm_weight(static_cast<std::size_t>(d));
    Data norm_bias(static_cast<std::size_t>(d));
    Data conv_weight(static_cast<std::size_t>(d) * CONV_WIDTH);
    Data conv_bias(static_cast<std::size_t>(d));
    const std::size_t history_cells = static_cast<std::size_t>(CONV_WIDTH - 1) * d;
    Data history(history_cells);
    Data x(4 * cells);
    Data qkv(3 * cells);
    Data keys(cells);
    Data values(cells);
    // La salida de todas, y lo que tiene antes de sumarle nada.
    const std::size_t out_cells = static_cast<std::size_t>(most) * std::max(4 * d, shape.vocab);
    const std::vector<float> before = random_values(out_cells, 1.f);
    std::vector<float> out(out_cells);
    std::vector<float> branch(out_cells);
    std::vector<float> from_gpu(out_cells);
    Buffer<float> device_out(out_cells);

    std::vector<Operation> operations;
    operations.push_back(
        {"embed",
         d,
         [&](ThreadPool*, int rows) {
           cpu::embed(
               tokens.data(), 0, tok_emb.host.data(), pos_emb.host.data(), out.data(), rows, d);
         },
         [&](int rows) {
           gpu::embed(device_tokens.data(),
                      0,
                      tok_emb.device.data(),
                      pos_emb.device.data(),
                      device_out.data(),
                      rows,
                      d);
         },
         [&](int rows) {
           device_tokens.upload(tokens.data(), static_cast<std::size_t>(rows));
         },
         false});
    operations.push_back({"layer_norm",
                          d,
                          [&](ThreadPool* pool, int rows) {
                            const float* weight = norm_weight.host.data();
                            const float* bias = norm_bias.host.data();
                            if (pool == nullptr) {
                              cpu::layer_norm(x.host.data(), weight, bias, out.data(), rows, d);
                            } else {
                              cpu_mt::layer_norm(
                                  *pool, x.host.data(), weight, bias, out.data(), rows, d, 1);
                            }
                          },
                          [&](int rows) {
                            gpu::opt::layer_norm(x.device.data(),
                                                 norm_weight.device.data(),
                                                 norm_bias.device.data(),
                                                 device_out.data(),
                                                 rows,
                                                 d);
                          },
                          [&](int rows) {
                            x.upload(static_cast<std::size_t>(rows) * d);
                          }});
    operations.push_back({"causal_conv",
                          d,
                          [&](ThreadPool*, int rows) {
                            cpu::causal_conv(x.host.data(),
                                             history.host.data(),
                                             conv_weight.host.data(),
                                             conv_bias.host.data(),
                                             branch.data(),
                                             rows,
                                             d,
                                             CONV_WIDTH);
                            cpu::add(out.data(), branch.data(), static_cast<std::size_t>(rows) * d);
                          },
                          [&](int rows) {
                            gpu::opt::causal_conv_add(x.device.data(),
                                                      history.device.data(),
                                                      conv_weight.device.data(),
                                                      conv_bias.device.data(),
                                                      device_out.data(),
                                                      rows,
                                                      d,
                                                      CONV_WIDTH);
                          },
                          [&](int rows) {
                            x.upload(static_cast<std::size_t>(rows) * d);
                            history.upload(history_cells);
                          },
                          false,
                          true});
    operations.push_back({"attention",
                          d,
                          [&](ThreadPool* pool, int rows) {
                            // Incluye guardar las claves y los valores, que es como los recibe.
                            cpu::store_keys_values(qkv.host.data(),
                                                   keys.host.data(),
                                                   values.host.data(),
                                                   rows,
                                                   0,
                                                   heads,
                                                   head_dim,
                                                   most);
                            if (pool == nullptr) {
                              cpu::attention(qkv.host.data(),
                                             3 * d,
                                             keys.host.data(),
                                             values.host.data(),
                                             out.data(),
                                             rows,
                                             0,
                                             heads,
                                             head_dim,
                                             most,
                                             0);
                            } else {
                              cpu_mt::attention(*pool,
                                                qkv.host.data(),
                                                3 * d,
                                                keys.host.data(),
                                                values.host.data(),
                                                out.data(),
                                                rows,
                                                0,
                                                heads,
                                                head_dim,
                                                most,
                                                0,
                                                1);
                            }
                          },
                          [&](int rows) {
                            gpu::store_keys_values(qkv.device.data(),
                                                   keys.device.data(),
                                                   values.device.data(),
                                                   rows,
                                                   0,
                                                   heads,
                                                   head_dim,
                                                   most);
                            gpu::opt::attention(qkv.device.data(),
                                                3 * d,
                                                keys.device.data(),
                                                values.device.data(),
                                                device_out.data(),
                                                rows,
                                                0,
                                                heads,
                                                head_dim,
                                                most,
                                                0);
                          },
                          [&](int rows) {
                            qkv.upload(static_cast<std::size_t>(rows) * 3 * d);
                          }});

    const Weights to_qkv(d, 3 * d);
    const Weights to_proj(d, d);
    const Weights to_hidden(d, 4 * d);
    const Weights from_hidden(4 * d, d);
    const Weights to_logits(d, shape.vocab);
    const auto linear = [&](const char* name, const Weights& layer, Finish finish) {
      const Weights* const weights = &layer;
      const int in = layer.in;
      const int outputs = layer.out;
      operations.push_back({name,
                            outputs,
                            [&, weights, in, outputs, finish](ThreadPool* pool, int rows) {
                              const std::size_t written = static_cast<std::size_t>(rows) * outputs;
                              float* y = finish == Finish::Add ? branch.data() : out.data();
                              if (pool == nullptr) {
                                cpu::linear_axpy_blocked(x.host.data(),
                                                         weights->transposed.data(),
                                                         weights->bias.host.data(),
                                                         y,
                                                         rows,
                                                         in,
                                                         outputs);
                              } else {
                                // De a 4 filas, que es de a cuantas trabaja la capa lineal.
                                cpu_mt::linear_by_rows(*pool,
                                                       x.host.data(),
                                                       weights->transposed.data(),
                                                       weights->bias.host.data(),
                                                       y,
                                                       rows,
                                                       in,
                                                       outputs,
                                                       4);
                              }
                              if (finish == Finish::Add) {
                                cpu::add(out.data(), branch.data(), written);
                              } else if (finish == Finish::Gelu && pool == nullptr) {
                                cpu::gelu(out.data(), written);
                              } else if (finish == Finish::Gelu) {
                                // De a 16 valores, una linea de cache.
                                cpu_mt::gelu(*pool, out.data(), written, 16);
                              }
                            },
                            [&, weights, in, outputs, finish](int rows) {
                              gpu::opt::linear(x.device.data(),
                                               weights->matrix.device.data(),
                                               weights->bias.device.data(),
                                               device_out.data(),
                                               rows,
                                               in,
                                               outputs,
                                               finish);
                            },
                            [&, in](int rows) {
                              x.upload(static_cast<std::size_t>(rows) * in);
                            },
                            true,
                            finish == Finish::Add});
    };
    linear("linear_qkv", to_qkv, Finish::Write);
    linear("linear_proj", to_proj, Finish::Add);
    linear("linear_fc1", to_hidden, Finish::Gelu);
    linear("linear_fc2", from_hidden, Finish::Add);
    linear("linear_logits", to_logits, Finish::Write);

    std::vector<std::string> lines;
    for (const Operation& operation : operations) {
      std::string alone = operation.name + ", solo el kernel";
      std::string copied = operation.name + ", con copias";
      alone.resize(32, ' ');
      copied.resize(32, ' ');
      for (const int rows : shape.rows) {
        const std::size_t written = static_cast<std::size_t>(rows) * operation.out_width;
        const std::string params = "d_model=" + std::to_string(d) + " kernel=" + operation.name +
                                   " rows=" + std::to_string(rows);
        double best = std::numeric_limits<double>::infinity();
        const auto on_cpu = [&](const char* variant, const std::string& extra, ThreadPool* pool) {
          std::copy(before.begin(), before.begin() + static_cast<long>(written), out.begin());
          const bench::Stats stats = bench::measure_cpu(options_, [&] {
            operation.on_cpu(pool, rows);
          });
          report_.add(variant, params + extra, stats);
          best = std::min(best, stats.median_us);
        };
        // Con muchas filas un hilo no puede ser la mejor forma, y tardaria minutos.
        if (rows <= MOST_FOR_ONE_THREAD || !operation.parallel) {
          on_cpu("cpu_opt", "", nullptr);
        }
        for (const std::unique_ptr<ThreadPool>& pool : pools_) {
          if (operation.parallel) {
            on_cpu("cpu_mt", " threads=" + std::to_string(pool->threads()), pool.get());
          }
        }

        const auto upload = [&] {
          operation.upload(rows);
          if (operation.adds) {
            device_out.upload(before.data(), written);
          }
        };
        upload();
        const bench::Stats kernel = bench::measure_gpu(options_, [&] {
          operation.on_gpu(rows);
        });
        report_.add("gpu_opt", params, kernel);
        const bench::Stats end_to_end = bench::measure_gpu(options_, [&] {
          upload();
          operation.on_gpu(rows);
          device_out.download(from_gpu.data(), written);
        });
        report_.add("gpu_opt_e2e", params, end_to_end);

        // Lo que quedo de la ultima vuelta contra la misma cuenta en un hilo.
        std::copy(before.begin(), before.begin() + static_cast<long>(written), out.begin());
        operation.on_cpu(nullptr, rows);
        bench::check(params, from_gpu.data(), out.data(), written, false, accuracy_);

        char text[32];
        std::snprintf(text, sizeof text, " %7.2f", best / kernel.median_us);
        alone += text;
        std::snprintf(text, sizeof text, " %7.2f", best / end_to_end.median_us);
        copied += text;
      }
      lines.push_back(alone);
      lines.push_back(copied);
    }
    std::printf(
        "\nd_model %d: veces que la GPU es mas rapida que la mejor CPU, por filas\n%-32s", d, "");
    for (const int rows : shape.rows) {
      std::printf(" %7d", rows);
    }
    std::printf("\n");
    for (const std::string& line : lines) {
      std::printf("%s\n", line.c_str());
    }
  }

  void print_accuracy() const {
    std::printf("\nmayor diferencia con la CPU: %.3g, sobre valores de hasta %.3g\n",
                accuracy_.error,
                accuracy_.largest);
  }

 private:
  const bench::Options& options_;
  bench::Report& report_;
  const std::vector<std::unique_ptr<ThreadPool>>& pools_;
  bench::Accuracy accuracy_;
};

}

int main(int argc, char** argv) {
  const bench::Options options = bench::parse_options(argc, argv);
  const int available = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  std::vector<std::unique_ptr<ThreadPool>> pools;
  for (const int threads : options.quick ? std::vector<int>{2} : std::vector<int>{8, 16}) {
    if (threads <= available) {
      pools.push_back(std::make_unique<ThreadPool>(threads));
    }
  }
  bench::Report report(
      "gpu_crossover",
      "desde cuantas filas le gana a la CPU cada kernel del motor, con copias y sin",
      options,
      bench::gpu_environment());
  Crossover crossover(options, report, pools);
  if (options.quick) {
    crossover.measure({16, 2, 32, {1, 4}});
  } else {
    crossover.measure({256, 4, 1024, {1, 2, 4, 8, 16, 32, 64, 128, 256}});
    crossover.measure({1024, 16, 1024, {1, 2, 4, 8, 16, 32, 64, 128, 256, 2048}});
  }
  crossover.print_accuracy();
  if (!BY_BACKEND(true, false)) {
    std::printf("aviso: la GPU es la emulacion en CPU; sus tiempos no dicen nada de una GPU\n");
  }
  return 0;
}
