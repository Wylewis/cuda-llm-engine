// Cuanto gana cada operacion del motor cuando se reparte entre hilos, segun la
// cantidad de filas y de hilos. La capa lineal se reparte de dos maneras: por
// filas, donde cada hilo recorre la matriz entera, y por salidas, donde cada
// uno recorre solo su franja. Aqui se reparte siempre, aunque el trabajo sea
// chico: es lo que muestra desde que tamano conviene.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "bench/engine_model.h"
#include "bench/harness.h"
#include "src/engine/cpu_kernels.h"
#include "src/engine/cpu_mt_kernels.h"
#include "src/engine/thread_pool.h"
#include "src/engine/weights.h"

namespace {

namespace cpu = engine::cpu;
namespace cpu_mt = engine::cpu_mt;

struct Case {
  std::string variant;
  std::string kernel;
  // Hace la operacion con `rows` filas y deja el resultado en `out`.
  std::function<void(engine::ThreadPool&, int rows, float* out)> run;
  // Cuantos valores de `out` escribe con `rows` filas.
  std::function<std::size_t(int rows)> cells;
  // Cuantos float se corre la salida respecto de un limite de linea de cache.
  int shift = 0;
};

}

int main(int argc, char** argv) {
  std::string model = "models/tinystories";
  const bench::Options options = bench::parse_options(
      argc, argv, {{"--model", "CARPETA", "modelo que se mide (models/tinystories)", &model}});
  const engine::Weights weights = bench::load_model(options, model);
  const engine::Config& config = weights.config();
  const engine::LayerWeights& layer = weights.layer(0);
  const std::vector<int> thread_counts = bench::thread_counts(options);

  const int d = config.d_model;
  const int heads = config.n_heads;
  const int head_dim = config.head_dim();
  const int max_rows = config.context;
  const std::size_t cells = static_cast<std::size_t>(max_rows) * d;

  std::vector<int> row_counts;
  for (int rows = 1; rows < max_rows; rows *= 4) {
    row_counts.push_back(rows);
  }
  row_counts.push_back(max_rows);

  // Las entradas de cada operacion son la salida de las anteriores, como en
  // la primera capa del modelo.
  const std::vector<engine::Token> tokens = bench::sample_tokens(max_rows, config.vocab_size, 7);
  std::vector<float> x(cells);
  std::vector<float> normed(cells);
  std::vector<float> qkv(3 * cells);
  std::vector<float> keys(cells);
  std::vector<float> values(cells);
  std::vector<float> mixed(cells);
  std::vector<float> hidden(4 * cells);
  std::vector<float> activated(4 * cells);
  cpu::embed(tokens.data(), 0, weights.tok_emb(), weights.pos_emb(), x.data(), max_rows, d);
  cpu::layer_norm(x.data(), layer.ln2_weight, layer.ln2_bias, normed.data(), max_rows, d);
  cpu::linear(normed.data(), layer.qkv_weight, layer.qkv_bias, qkv.data(), max_rows, d, 3 * d);
  cpu::store_keys_values(
      qkv.data(), keys.data(), values.data(), max_rows, 0, heads, head_dim, max_rows);
  cpu::attention(qkv.data(),
                 3 * d,
                 keys.data(),
                 values.data(),
                 mixed.data(),
                 max_rows,
                 0,
                 heads,
                 head_dim,
                 max_rows,
                 0);
  cpu::layer_norm(x.data(), layer.ln3_weight, layer.ln3_bias, normed.data(), max_rows, d);
  cpu::linear(normed.data(), layer.fc1_weight, layer.fc1_bias, hidden.data(), max_rows, d, 4 * d);
  activated = hidden;
  cpu::gelu(activated.data(), activated.size());

  const auto transposed = [](const float* matrix, int rows, int cols) {
    std::vector<float> result(static_cast<std::size_t>(rows) * cols);
    cpu::transpose(matrix, result.data(), rows, cols);
    return result;
  };
  const std::vector<float> qkv_t = transposed(layer.qkv_weight, 3 * d, d);
  const std::vector<float> proj_t = transposed(layer.proj_weight, d, d);
  const std::vector<float> fc1_t = transposed(layer.fc1_weight, 4 * d, d);
  const std::vector<float> fc2_t = transposed(layer.fc2_weight, d, 4 * d);

  struct Linear {
    std::string name;
    const float* input;
    const float* weight_t;
    const float* bias;
    int in;
    int out;
  };

  const std::vector<Linear> linears = {
      {"linear_qkv", normed.data(), qkv_t.data(), layer.qkv_bias, d, 3 * d},
      {"linear_proj", mixed.data(), proj_t.data(), layer.proj_bias, d, d},
      {"linear_fc1", normed.data(), fc1_t.data(), layer.fc1_bias, d, 4 * d},
      {"linear_fc2", activated.data(), fc2_t.data(), layer.fc2_bias, 4 * d, d},
  };

  // Los granos son los mas chicos que tienen sentido: 4 filas, que es de a
  // cuantas trabaja la capa lineal, y 16 salidas o valores, una linea de cache.
  std::vector<Case> cases;
  for (const Linear& linear : linears) {
    const auto output_cells = [linear](int rows) {
      return static_cast<std::size_t>(rows) * linear.out;
    };
    cases.push_back({"by_rows",
                     linear.name,
                     [linear](engine::ThreadPool& pool, int rows, float* out) {
                       cpu_mt::linear_by_rows(pool,
                                              linear.input,
                                              linear.weight_t,
                                              linear.bias,
                                              out,
                                              rows,
                                              linear.in,
                                              linear.out,
                                              4);
                     },
                     output_cells});
    const auto by_outputs = [linear](engine::ThreadPool& pool, int rows, float* out) {
      cpu_mt::linear_by_outputs(
          pool, linear.input, linear.weight_t, linear.bias, out, rows, linear.in, linear.out, 16);
    };
    cases.push_back({"by_outputs", linear.name, by_outputs, output_cells});
    // Lo mismo con la salida corrida media linea de cache: el limite entre las
    // franjas de dos hilos cae en el medio de una linea y los dos escriben en ella.
    cases.push_back({"by_outputs_shared_lines", linear.name, by_outputs, output_cells, 8});
  }
  const auto model_cells = [d](int rows) {
    return static_cast<std::size_t>(rows) * d;
  };
  // Las `rows` primeras posiciones, cada una sobre las claves que ya vio: el prefill.
  cases.push_back({"by_pairs",
                   "attention",
                   [&](engine::ThreadPool& pool, int rows, float* out) {
                     cpu_mt::attention(pool,
                                       qkv.data(),
                                       3 * d,
                                       keys.data(),
                                       values.data(),
                                       out,
                                       rows,
                                       0,
                                       heads,
                                       head_dim,
                                       max_rows,
                                       0,
                                       1);
                   },
                   model_cells});
  // Una sola consulta, la de la posicion rows - 1, sobre `rows` claves: el decode.
  cases.push_back({"by_pairs",
                   "attention_step",
                   [&](engine::ThreadPool& pool, int rows, float* out) {
                     cpu_mt::attention(pool,
                                       qkv.data() + static_cast<std::size_t>(rows - 1) * 3 * d,
                                       3 * d,
                                       keys.data(),
                                       values.data(),
                                       out,
                                       1,
                                       rows - 1,
                                       heads,
                                       head_dim,
                                       max_rows,
                                       0,
                                       1);
                   },
                   [d](int) {
                     return static_cast<std::size_t>(d);
                   }});
  cases.push_back({"by_rows",
                   "layer_norm",
                   [&](engine::ThreadPool& pool, int rows, float* out) {
                     cpu_mt::layer_norm(
                         pool, x.data(), layer.ln1_weight, layer.ln1_bias, out, rows, d, 1);
                   },
                   model_cells});
  // La GELU trabaja en el lugar: cada vez se le devuelve su entrada, y esa
  // copia, que hace un solo hilo, va dentro del tiempo.
  cases.push_back({"by_values",
                   "gelu",
                   [&](engine::ThreadPool& pool, int rows, float* out) {
                     const std::size_t count = static_cast<std::size_t>(rows) * 4 * d;
                     std::copy(
                         hidden.begin(), hidden.begin() + static_cast<std::ptrdiff_t>(count), out);
                     cpu_mt::gelu(pool, out, count, 16);
                   },
                   [d](int rows) {
                     return static_cast<std::size_t>(rows) * 4 * d;
                   }});

  std::vector<std::unique_ptr<engine::ThreadPool>> pools;
  for (const int threads : thread_counts) {
    pools.push_back(std::make_unique<engine::ThreadPool>(threads));
  }

  bench::Report report("kernels_threads",
                       "cuanto gana cada operacion del motor al repartirse entre hilos",
                       options,
                       bench::host_environment());
  bench::describe_model(config);

  // Mediana por (variante, operacion, filas, hilos).
  std::map<std::tuple<std::string, std::string, int, int>, double> medians;
  // La salida empieza en un limite de linea de cache, de 64 bytes: con franjas
  // de un multiplo de 16 float, dos hilos nunca escriben en la misma linea.
  std::vector<float> storage(4 * cells + 32);
  float* out = storage.data();
  while (reinterpret_cast<std::uintptr_t>(out) % 64 != 0) {
    ++out;
  }
  std::vector<float> expected(4 * cells);
  for (const Case& c : cases) {
    for (const int rows : row_counts) {
      const std::size_t written = c.cells(rows);
      for (std::size_t index = 0; index < pools.size(); ++index) {
        const int threads = thread_counts[index];
        float* target = out + c.shift;
        const bench::Stats stats = bench::measure_cpu(options, [&] {
          c.run(*pools[index], rows, target);
        });
        // En la misma corrida: con cualquier cantidad de hilos sale lo mismo
        // que con uno, valor por valor.
        if (index == 0) {
          std::copy(target, target + written, expected.begin());
        } else if (!std::equal(target, target + written, expected.begin())) {
          std::fprintf(stderr,
                       "%s kernel=%s rows=%d threads=%d: no da lo mismo que con un hilo\n",
                       c.variant.c_str(),
                       c.kernel.c_str(),
                       rows,
                       threads);
          return 1;
        }
        report.add(c.variant,
                   "kernel=" + c.kernel + " rows=" + std::to_string(rows) +
                       " threads=" + std::to_string(threads),
                   stats);
        medians[{c.variant, c.kernel, rows, threads}] = stats.median_us;
      }
    }
  }

  for (const int rows : {1, max_rows}) {
    std::printf("\ncon %d fila%s: veces mas rapido que con un hilo\n%-24s %-16s %12s",
                rows,
                rows == 1 ? "" : "s",
                "reparto",
                "operacion",
                "1 hilo, us");
    for (const int threads : thread_counts) {
      if (threads > 1) {
        std::printf(" %8d", threads);
      }
    }
    std::printf("\n");
    for (const Case& c : cases) {
      const double one = medians.at({c.variant, c.kernel, rows, 1});
      std::printf("%-24s %-16s %12.2f", c.variant.c_str(), c.kernel.c_str(), one);
      for (const int threads : thread_counts) {
        if (threads > 1) {
          std::printf(" %8.2f", one / medians.at({c.variant, c.kernel, rows, threads}));
        }
      }
      std::printf("\n");
    }
  }
  if (options.quick) {
    std::printf("aviso: --quick usa un modelo minimo con pesos al azar, no el entrenado\n");
  }
  return 0;
}
