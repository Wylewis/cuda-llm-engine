// Cuanto tarda cada kernel de GPU en su primera version correcta y desde
// cuantas filas le gana a la misma operacion en CPU. La CPU se mide en un hilo
// (cpu_seq y, en las capas lineales, la forma rapida cpu_opt) y repartida entre
// hilos (cpu_mt). La GPU, de dos maneras: solo el kernel, con los datos ya en
// la GPU, y de extremo a extremo, subiendo la entrada desde el host y bajando
// la salida. Los pesos estan siempre en la GPU, como en el motor.
//
// Las operaciones trabajan sobre los pesos de la primera capa y sobre datos
// que salen de ellos, los mismos de kernels_bench.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "cuda_compat.h"
#include "bench/engine_model.h"
#include "bench/gpu_clock.h"
#include "bench/harness.h"
#include "src/engine/cpu_kernels.h"
#include "src/engine/cpu_mt_kernels.h"
#include "src/engine/gpu_buffer.h"
#include "src/engine/gpu_kernels.h"
#include "src/engine/thread_pool.h"
#include "src/engine/weights.h"

namespace {

namespace cpu = engine::cpu;
namespace cpu_mt = engine::cpu_mt;
namespace gpu = engine::gpu;
using gpu::Buffer;

// Una operacion, de todas las formas en que se mide. Las de CPU dejan el
// resultado en el arreglo de salida del host y la de GPU, en el de la GPU. Las
// funciones vacias son formas que esa operacion no tiene.
struct Case {
  std::string kernel;
  // Cuantos valores escribe con `rows` filas.
  std::function<std::size_t(int rows)> cells;
  std::function<void(int rows)> cpu_seq;
  std::function<void(int rows)> gpu_kernel;
  // Sube a la GPU lo que la operacion recibe; los pesos ya estan ahi.
  std::function<void(int rows)> upload;
  // Una forma mas rapida en un hilo.
  std::function<void(int rows)> cpu_opt;
  std::function<void(engine::ThreadPool&, int rows)> cpu_mt;
  // Para la operacion que trabaja en el lugar: deja la salida del host como
  // tiene que estar antes de aplicarla.
  std::function<void(int rows)> reset;
  // Si hace solo sumas: su resultado tiene que ser identico al de CPU.
  bool exact = false;
};

// Cuantas veces usa el modelo una operacion: `per_layer` en cada capa y `once`
// fuera de ellas, sobre `rows` filas.
struct Use {
  std::string kernel;
  int rows;
  int per_layer;
  int once;
};

using Medians = std::map<std::tuple<std::string, std::string, int>, double>;

bool has(const Medians& medians, const std::string& variant, const Case& c, int rows) {
  return medians.count({variant, c.kernel, rows}) > 0;
}

// La mejor CPU con esas filas: la mas rapida de las formas medidas, que es lo
// que hace el motor, que reparte entre hilos solo cuando conviene.
double best_cpu(const Medians& medians, const std::string& kernel, int rows) {
  double best = medians.at({"cpu_seq", kernel, rows});
  for (const char* variant : {"cpu_opt", "cpu_mt"}) {
    const auto found = medians.find({variant, kernel, rows});
    if (found != medians.end()) {
      best = std::min(best, found->second);
    }
  }
  return best;
}

// Las cantidades de filas con las que `variant` le gana a la mejor CPU, como
// texto. No alcanza con la primera: un kernel puede ganar en los tamanos del
// medio y volver a perder en el mas grande.
std::string wins(const Medians& medians,
                 const std::string& variant,
                 const std::string& kernel,
                 const std::vector<int>& row_counts) {
  std::string text;
  for (const int rows : row_counts) {
    if (medians.at({variant, kernel, rows}) < best_cpu(medians, kernel, rows)) {
      text += (text.empty() ? "" : ", ") + std::to_string(rows);
    }
  }
  return text.empty() ? "ninguna" : text;
}

// Compara `count` valores que bajaron de la GPU con los de CPU. Los da por
// buenos si distan menos que RELATIVE_TOLERANCE del mayor valor de la salida,
// o si son identicos cuando la operacion solo suma. Las cotas por operacion
// estan en tests/gpu_kernels_test.cu; aqui solo se descarta, en la misma
// corrida en que se mide, un kernel que calcule mal.
constexpr double RELATIVE_TOLERANCE = 1e-5;

struct Accuracy {
  double error = 0.0;
  double largest = 0.0;
};

void check(const std::string& what,
           const float* actual,
           const float* expected,
           std::size_t count,
           bool exact,
           Accuracy& worst) {
  double error = 0.0;
  double largest = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    error = std::max(error,
                     std::fabs(static_cast<double>(actual[i]) - static_cast<double>(expected[i])));
    largest = std::max(largest, std::fabs(static_cast<double>(expected[i])));
  }
  const double tolerance = exact ? 0.0 : RELATIVE_TOLERANCE * std::max(1.0, largest);
  // Negado a proposito: un NaN tampoco pasa.
  if (!(error <= tolerance)) {
    std::fprintf(stderr,
                 "%s: la GPU difiere de la CPU en %g y la tolerancia es %g\n",
                 what.c_str(),
                 error,
                 tolerance);
    std::exit(1);
  }
  worst.error = std::max(worst.error, error);
  worst.largest = std::max(worst.largest, largest);
}

void print_cell(const Medians& medians, const std::string& variant, const Case& c, int rows) {
  if (has(medians, variant, c, rows)) {
    std::printf(" %11.2f", medians.at({variant, c.kernel, rows}));
  } else {
    std::printf(" %11s", "-");
  }
}

}

int main(int argc, char** argv) {
  std::string model = "models/tinystories";
  std::string threads_text = "8";
  const bench::Options options = bench::parse_options(
      argc,
      argv,
      {{"--model", "CARPETA", "modelo que se mide (models/tinystories)", &model},
       {"--threads", "N", "hilos de la version de CPU repartida (8)", &threads_text}});
  const engine::Weights weights = bench::load_model(options, model);
  const engine::Config& config = weights.config();
  const engine::LayerWeights& layer = weights.layer(0);
  const int available = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  const int threads =
      std::max(1, std::min(options.quick ? 2 : std::atoi(threads_text.c_str()), available));

  const int d = config.d_model;
  const int vocab = config.vocab_size;
  const int heads = config.n_heads;
  const int head_dim = config.head_dim();
  const int width = config.conv_width;
  const int max_rows = config.context;
  const std::size_t cells = static_cast<std::size_t>(max_rows) * d;
  const std::size_t history_cells = static_cast<std::size_t>(width - 1) * d;
  const std::size_t out_cells = std::max(4 * cells, static_cast<std::size_t>(max_rows) * vocab);

  std::vector<int> row_counts;
  for (int rows = 1; rows < max_rows; rows *= 4) {
    row_counts.push_back(rows);
  }
  row_counts.push_back(max_rows);

  // Las entradas de cada operacion son la salida de las anteriores, como en
  // la primera capa del modelo, calculadas una vez sobre todas las filas.
  const std::vector<engine::Token> tokens = bench::sample_tokens(max_rows, vocab, 7);
  std::vector<float> x(cells);
  std::vector<float> normed(cells);
  std::vector<float> history(history_cells, 0.f);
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
  cpu::layer_norm(x.data(), layer.ln1_weight, layer.ln1_bias, normed.data(), max_rows, d);

  const auto transposed = [](const float* matrix, int rows, int cols) {
    std::vector<float> result(static_cast<std::size_t>(rows) * cols);
    cpu::transpose(matrix, result.data(), rows, cols);
    return result;
  };
  const std::vector<float> qkv_t = transposed(layer.qkv_weight, 3 * d, d);
  const std::vector<float> proj_t = transposed(layer.proj_weight, d, d);
  const std::vector<float> fc1_t = transposed(layer.fc1_weight, 4 * d, d);
  const std::vector<float> fc2_t = transposed(layer.fc2_weight, d, 4 * d);
  const std::vector<float> tok_emb_t = transposed(weights.tok_emb(), vocab, d);

  // Los pesos en la GPU, una vez.
  const auto on_device = [](const float* host, std::size_t count) {
    return Buffer<float>(host, count);
  };
  const std::size_t dd = static_cast<std::size_t>(d);
  const Buffer<float> device_tok_emb = on_device(weights.tok_emb(), vocab * dd);
  const Buffer<float> device_pos_emb = on_device(weights.pos_emb(), max_rows * dd);
  const Buffer<float> device_ln1_weight = on_device(layer.ln1_weight, dd);
  const Buffer<float> device_ln1_bias = on_device(layer.ln1_bias, dd);
  const Buffer<float> device_conv_weight = on_device(layer.conv_weight, dd * width);
  const Buffer<float> device_conv_bias = on_device(layer.conv_bias, dd);
  const Buffer<float> device_qkv_weight = on_device(layer.qkv_weight, 3 * dd * dd);
  const Buffer<float> device_qkv_bias = on_device(layer.qkv_bias, 3 * dd);
  const Buffer<float> device_proj_weight = on_device(layer.proj_weight, dd * dd);
  const Buffer<float> device_proj_bias = on_device(layer.proj_bias, dd);
  const Buffer<float> device_fc1_weight = on_device(layer.fc1_weight, 4 * dd * dd);
  const Buffer<float> device_fc1_bias = on_device(layer.fc1_bias, 4 * dd);
  const Buffer<float> device_fc2_weight = on_device(layer.fc2_weight, 4 * dd * dd);
  const Buffer<float> device_fc2_bias = on_device(layer.fc2_bias, dd);

  // Las entradas en la GPU. Cada operacion sube las suyas antes de medirse.
  Buffer<engine::Token> device_tokens(static_cast<std::size_t>(max_rows));
  Buffer<float> device_x(cells);
  Buffer<float> device_normed(cells);
  Buffer<float> device_history(history_cells);
  Buffer<float> device_mixed(cells);
  Buffer<float> device_hidden(4 * cells);
  Buffer<float> device_activated(4 * cells);
  Buffer<float> device_out(out_cells);

  std::vector<float> out(out_cells);
  std::vector<float> gpu_out(out_cells);
  std::vector<float> expected(out_cells);

  const auto model_cells = [d](int rows) {
    return static_cast<std::size_t>(rows) * d;
  };

  std::vector<Case> cases;
  {
    Case c;
    c.kernel = "embed";
    c.cells = model_cells;
    c.cpu_seq = [&](int rows) {
      cpu::embed(tokens.data(), 0, weights.tok_emb(), weights.pos_emb(), out.data(), rows, d);
    };
    c.gpu_kernel = [&](int rows) {
      gpu::embed(device_tokens.data(),
                 0,
                 device_tok_emb.data(),
                 device_pos_emb.data(),
                 device_out.data(),
                 rows,
                 d);
    };
    c.upload = [&](int rows) {
      device_tokens.upload(tokens.data(), static_cast<std::size_t>(rows));
    };
    c.exact = true;
    cases.push_back(c);
  }
  {
    Case c;
    c.kernel = "layer_norm";
    c.cells = model_cells;
    c.cpu_seq = [&](int rows) {
      cpu::layer_norm(x.data(), layer.ln1_weight, layer.ln1_bias, out.data(), rows, d);
    };
    c.cpu_mt = [&](engine::ThreadPool& pool, int rows) {
      cpu_mt::layer_norm(pool, x.data(), layer.ln1_weight, layer.ln1_bias, out.data(), rows, d, 1);
    };
    c.gpu_kernel = [&](int rows) {
      gpu::layer_norm(device_x.data(),
                      device_ln1_weight.data(),
                      device_ln1_bias.data(),
                      device_out.data(),
                      rows,
                      d);
    };
    c.upload = [&](int rows) {
      device_x.upload(x.data(), model_cells(rows));
    };
    cases.push_back(c);
  }
  {
    Case c;
    c.kernel = "causal_conv";
    c.cells = model_cells;
    c.cpu_seq = [&](int rows) {
      cpu::causal_conv(normed.data(),
                       history.data(),
                       layer.conv_weight,
                       layer.conv_bias,
                       out.data(),
                       rows,
                       d,
                       width);
    };
    c.gpu_kernel = [&](int rows) {
      gpu::causal_conv(device_normed.data(),
                       device_history.data(),
                       device_conv_weight.data(),
                       device_conv_bias.data(),
                       device_out.data(),
                       rows,
                       d,
                       width);
    };
    c.upload = [&](int rows) {
      device_normed.upload(normed.data(), model_cells(rows));
      device_history.upload(history.data(), history.size());
    };
    cases.push_back(c);
  }

  struct Linear {
    std::string name;
    const float* input;
    Buffer<float>* device_input;
    const float* weight;
    const float* weight_t;
    const float* device_weight;
    const float* bias;
    const float* device_bias;
    int in;
    int out;
  };

  const Linear linear_qkv = {"linear_qkv",
                             normed.data(),
                             &device_normed,
                             layer.qkv_weight,
                             qkv_t.data(),
                             device_qkv_weight.data(),
                             layer.qkv_bias,
                             device_qkv_bias.data(),
                             d,
                             3 * d};
  const Linear linear_proj = {"linear_proj",
                              mixed.data(),
                              &device_mixed,
                              layer.proj_weight,
                              proj_t.data(),
                              device_proj_weight.data(),
                              layer.proj_bias,
                              device_proj_bias.data(),
                              d,
                              d};
  const Linear linear_fc1 = {"linear_fc1",
                             normed.data(),
                             &device_normed,
                             layer.fc1_weight,
                             fc1_t.data(),
                             device_fc1_weight.data(),
                             layer.fc1_bias,
                             device_fc1_bias.data(),
                             d,
                             4 * d};
  const Linear linear_fc2 = {"linear_fc2",
                             activated.data(),
                             &device_activated,
                             layer.fc2_weight,
                             fc2_t.data(),
                             device_fc2_weight.data(),
                             layer.fc2_bias,
                             device_fc2_bias.data(),
                             4 * d,
                             d};
  // Los logits: contra la tabla de embeddings y sin bias.
  const Linear linear_logits = {"linear_logits",
                                normed.data(),
                                &device_normed,
                                weights.tok_emb(),
                                tok_emb_t.data(),
                                device_tok_emb.data(),
                                nullptr,
                                nullptr,
                                d,
                                vocab};

  const auto linear_case = [&](const Linear& linear) {
    Case c;
    c.kernel = linear.name;
    c.cells = [linear](int rows) {
      return static_cast<std::size_t>(rows) * linear.out;
    };
    c.cpu_seq = [&out, linear](int rows) {
      cpu::linear(
          linear.input, linear.weight, linear.bias, out.data(), rows, linear.in, linear.out);
    };
    c.cpu_opt = [&out, linear](int rows) {
      cpu::linear_axpy_blocked(
          linear.input, linear.weight_t, linear.bias, out.data(), rows, linear.in, linear.out);
    };
    // De a 4 filas, que es de a cuantas trabaja la capa lineal.
    c.cpu_mt = [&out, linear](engine::ThreadPool& pool, int rows) {
      cpu_mt::linear_by_rows(pool,
                             linear.input,
                             linear.weight_t,
                             linear.bias,
                             out.data(),
                             rows,
                             linear.in,
                             linear.out,
                             4);
    };
    c.gpu_kernel = [&device_out, linear](int rows) {
      gpu::linear(linear.device_input->data(),
                  linear.device_weight,
                  linear.device_bias,
                  device_out.data(),
                  rows,
                  linear.in,
                  linear.out);
    };
    c.upload = [linear](int rows) {
      linear.device_input->upload(linear.input, static_cast<std::size_t>(rows) * linear.in);
    };
    return c;
  };

  cases.push_back(linear_case(linear_qkv));
  cases.push_back(linear_case(linear_proj));
  cases.push_back(linear_case(linear_fc1));
  {
    const auto hidden_cells = [d](int rows) {
      return static_cast<std::size_t>(rows) * 4 * d;
    };
    Case c;
    c.kernel = "gelu";
    c.cells = hidden_cells;
    // En CPU la GELU trabaja en el lugar: cada vez se le devuelve su entrada,
    // y esa copia va dentro del tiempo, como en kernels_bench. En la GPU lee
    // de un arreglo y escribe en otro, y no hace falta.
    c.cpu_seq = [&, hidden_cells](int rows) {
      std::memcpy(out.data(), hidden.data(), hidden_cells(rows) * sizeof(float));
      cpu::gelu(out.data(), hidden_cells(rows));
    };
    // De a 16 valores, una linea de cache.
    c.cpu_mt = [&, hidden_cells](engine::ThreadPool& pool, int rows) {
      std::memcpy(out.data(), hidden.data(), hidden_cells(rows) * sizeof(float));
      cpu_mt::gelu(pool, out.data(), hidden_cells(rows), 16);
    };
    c.gpu_kernel = [&, hidden_cells](int rows) {
      gpu::gelu(device_hidden.data(), device_out.data(), hidden_cells(rows));
    };
    c.upload = [&, hidden_cells](int rows) {
      device_hidden.upload(hidden.data(), hidden_cells(rows));
    };
    cases.push_back(c);
  }
  cases.push_back(linear_case(linear_fc2));
  {
    // out += x. Antes de sumar, la salida tiene las filas de `normed`.
    Case c;
    c.kernel = "add";
    c.cells = model_cells;
    c.reset = [&](int rows) {
      std::copy(normed.begin(),
                normed.begin() + static_cast<std::ptrdiff_t>(model_cells(rows)),
                out.begin());
    };
    c.cpu_seq = [&](int rows) {
      cpu::add(out.data(), x.data(), model_cells(rows));
    };
    c.gpu_kernel = [&](int rows) {
      gpu::add(device_out.data(), device_x.data(), model_cells(rows));
    };
    c.upload = [&](int rows) {
      device_x.upload(x.data(), model_cells(rows));
      device_out.upload(normed.data(), model_cells(rows));
    };
    c.exact = true;
    cases.push_back(c);
  }
  cases.push_back(linear_case(linear_logits));

  engine::ThreadPool pool(threads);
  const std::string threads_param = " threads=" + std::to_string(threads);

  bench::Report report(
      "gpu_kernels",
      "desde cuantas filas le gana cada kernel de GPU, en su primera version, a la CPU",
      options,
      bench::gpu_environment());
  bench::describe_model(config);

  Medians medians;
  std::map<std::string, Accuracy> accuracy;
  for (const Case& c : cases) {
    for (const int rows : row_counts) {
      const std::size_t written = c.cells(rows);
      const std::string params = "kernel=" + c.kernel + " rows=" + std::to_string(rows);
      const auto record = [&](const std::string& variant, const bench::Stats& stats) {
        report.add(variant, variant == "cpu_mt" ? params + threads_param : params, stats);
        medians[{variant, c.kernel, rows}] = stats.median_us;
      };
      // Lo que dejo la ultima forma de CPU es lo mismo que dejo cpu_seq.
      const auto same_as_expected = [&](const char* variant) {
        if (c.reset) {
          return;
        }
        if (!std::equal(expected.begin(),
                        expected.begin() + static_cast<std::ptrdiff_t>(written),
                        out.begin())) {
          std::fprintf(stderr, "%s %s: no da lo mismo que cpu_seq\n", variant, params.c_str());
          std::exit(1);
        }
      };

      if (c.reset) {
        c.reset(rows);
      }
      c.cpu_seq(rows);
      std::copy(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(written), expected.begin());

      record("cpu_seq", bench::measure_cpu(options, [&] {
               c.cpu_seq(rows);
             }));
      if (c.cpu_opt) {
        record("cpu_opt", bench::measure_cpu(options, [&] {
                 c.cpu_opt(rows);
               }));
        same_as_expected("cpu_opt");
      }
      if (c.cpu_mt) {
        record("cpu_mt", bench::measure_cpu(options, [&] {
                 c.cpu_mt(pool, rows);
               }));
        same_as_expected("cpu_mt");
      }

      // Solo el kernel: la entrada ya esta en la GPU y el resultado se queda ahi.
      c.upload(rows);
      record("gpu_naive", bench::measure_gpu(options, [&] {
               c.gpu_kernel(rows);
             }));

      // De extremo a extremo: la entrada sube, el kernel corre y la salida baja.
      record("gpu_naive_e2e", bench::measure_gpu(options, [&] {
               c.upload(rows);
               c.gpu_kernel(rows);
               device_out.download(gpu_out.data(), written);
             }));

      check(params, gpu_out.data(), expected.data(), written, c.exact, accuracy[c.kernel]);
    }
  }

  // Por que una capa lineal de una fila tarda lo que tarda: fc2 con una fila y
  // solo sus primeras `outputs` salidas. Cada hilo hace siempre los mismos
  // 4 d productos, uno tras otro; cambia cuantos hilos leen a la vez, cada uno
  // su fila de la matriz.
  std::vector<int> output_counts;
  for (int outputs = 1; outputs <= d; outputs *= 2) {
    output_counts.push_back(outputs);
  }
  std::map<int, double> outputs_us;
  device_activated.upload(activated.data(), 4 * dd);
  for (const int outputs : output_counts) {
    const std::string params = "outputs=" + std::to_string(outputs);
    const bench::Stats stats = bench::measure_gpu(options, [&] {
      gpu::linear(device_activated.data(),
                  device_fc2_weight.data(),
                  device_fc2_bias.data(),
                  device_out.data(),
                  1,
                  4 * d,
                  outputs);
    });
    report.add("gpu_naive_outputs", params, stats);
    outputs_us[outputs] = stats.median_us;
    cpu::linear(
        activated.data(), layer.fc2_weight, layer.fc2_bias, expected.data(), 1, 4 * d, outputs);
    device_out.download(gpu_out.data(), static_cast<std::size_t>(outputs));
    check("gpu_naive_outputs " + params,
          gpu_out.data(),
          expected.data(),
          static_cast<std::size_t>(outputs),
          false,
          accuracy["linear_fc2"]);
  }

  // Lo mismo desde el otro lado: fc1 con todas las filas y todas sus salidas,
  // leyendo solo las primeras `inputs` entradas. La matriz se toma como si
  // fuera de [4 d x inputs]: con pocas entradas, las filas que leen los 32
  // hilos de un warp quedan juntas en la memoria.
  std::vector<int> input_counts;
  for (int inputs = 1; inputs <= d; inputs *= 2) {
    input_counts.push_back(inputs);
  }
  std::map<int, double> inputs_us;
  device_normed.upload(normed.data(), cells);
  for (const int inputs : input_counts) {
    const std::string params = "inputs=" + std::to_string(inputs);
    const bench::Stats stats = bench::measure_gpu(options, [&] {
      gpu::linear(device_normed.data(),
                  device_fc1_weight.data(),
                  device_fc1_bias.data(),
                  device_out.data(),
                  max_rows,
                  inputs,
                  4 * d);
    });
    report.add("gpu_naive_inputs", params, stats);
    inputs_us[inputs] = stats.median_us;
    cpu::linear(
        normed.data(), layer.fc1_weight, layer.fc1_bias, expected.data(), max_rows, inputs, 4 * d);
    device_out.download(gpu_out.data(), 4 * cells);
    check("gpu_naive_inputs " + params,
          gpu_out.data(),
          expected.data(),
          4 * cells,
          false,
          accuracy["linear_fc1"]);
  }

  // Por que el arnes hace trabajar a la tarjeta antes de medir y usa corridas
  // largas: los mismos dos kernels sin ese trabajo previo, tras 2 segundos de
  // reposo y con corridas de distinta duracion.
  struct Sustained {
    std::string kernel;
    int rows;
    std::function<void()> run;
  };

  const std::vector<Sustained> sustained = {
      {"linear_fc2",
       1,
       [&] {
         gpu::linear(device_activated.data(),
                     device_fc2_weight.data(),
                     device_fc2_bias.data(),
                     device_out.data(),
                     1,
                     4 * d,
                     d);
       }},
      {"linear_fc1",
       max_rows,
       [&] {
         gpu::linear(device_normed.data(),
                     device_fc1_weight.data(),
                     device_fc1_bias.data(),
                     device_out.data(),
                     max_rows,
                     d,
                     4 * d);
       }},
  };
  const std::vector<double> batch_lengths_ms = {0.125, 0.5, 2.0, 8.0, 32.0, 128.0};
  std::map<std::pair<std::string, double>, bench::Stats> batch_stats;
  for (const Sustained& kernel : sustained) {
    for (const double batch_ms : batch_lengths_ms) {
      bench::Options batch_options = options;
      if (!options.quick) {
        batch_options.gpu_min_batch_us = 1000.0 * batch_ms;
        batch_options.gpu_ramp_us = 0.0;
        std::this_thread::sleep_for(std::chrono::seconds(2));
      }
      char length[32];
      std::snprintf(length, sizeof length, "%g", batch_ms);
      const bench::Stats stats = bench::measure_gpu(batch_options, kernel.run);
      report.add("gpu_naive_batch",
                 "kernel=" + kernel.kernel + " rows=" + std::to_string(kernel.rows) +
                     " batch_ms=" + length,
                 stats);
      batch_stats[{kernel.kernel, batch_ms}] = stats;
    }
  }

  std::printf(
      "\nmedianas en microsegundos; las dos ultimas columnas son cuantas veces mas rapida\n"
      "que la mejor CPU es la GPU: solo el kernel y con sus copias\n");
  std::printf("%-14s %6s %11s %11s %11s %11s %11s %9s %9s\n",
              "operacion",
              "filas",
              "cpu_seq",
              "cpu_opt",
              "cpu_mt",
              "gpu_naive",
              "con copias",
              "kernel",
              "copias");
  for (const Case& c : cases) {
    for (const int rows : row_counts) {
      std::printf("%-14s %6d", c.kernel.c_str(), rows);
      for (const char* variant : {"cpu_seq", "cpu_opt", "cpu_mt", "gpu_naive", "gpu_naive_e2e"}) {
        print_cell(medians, variant, c, rows);
      }
      const double cpu_us = best_cpu(medians, c.kernel, rows);
      std::printf(" %9.2f %9.2f\n",
                  cpu_us / medians.at({"gpu_naive", c.kernel, rows}),
                  cpu_us / medians.at({"gpu_naive_e2e", c.kernel, rows}));
    }
  }

  std::printf("\ncon cuantas filas la GPU le gana a la mejor CPU, con cpu_mt de %d hilos\n",
              threads);
  std::printf("%-14s %-24s %-24s\n", "operacion", "solo el kernel", "con sus copias");
  for (const Case& c : cases) {
    std::printf("%-14s %-24s %-24s\n",
                c.kernel.c_str(),
                wins(medians, "gpu_naive", c.kernel, row_counts).c_str(),
                wins(medians, "gpu_naive_e2e", c.kernel, row_counts).c_str());
  }

  std::printf(
      "\nla capa fc2 con una fila y solo sus primeras salidas: cada hilo hace %d productos\n"
      "%10s %12s %24s\n",
      4 * d,
      "salidas",
      "mediana, us",
      "ns por producto del hilo");
  for (const int outputs : output_counts) {
    std::printf("%10d %12.2f %24.1f\n",
                outputs,
                outputs_us.at(outputs),
                1e3 * outputs_us.at(outputs) / (4 * d));
  }

  std::printf(
      "\nla capa fc1 con %d filas y %d salidas, leyendo solo sus primeras entradas\n"
      "%10s %12s %24s\n",
      max_rows,
      4 * d,
      "entradas",
      "mediana, us",
      "ps por producto");
  for (const int inputs : input_counts) {
    const double products = static_cast<double>(max_rows) * 4 * d * inputs;
    std::printf("%10d %12.2f %24.2f\n",
                inputs,
                inputs_us.at(inputs),
                1e6 * inputs_us.at(inputs) / products);
  }

  std::printf(
      "\ntras 2 s de reposo y sin trabajo previo: el tiempo por lanzamiento segun cuanto\n"
      "dura cada corrida, en microsegundos, y cuantos lanzamientos seguidos tiene\n%-14s %6s",
      "operacion",
      "filas");
  for (const double batch_ms : batch_lengths_ms) {
    std::printf(" %9g ms %5s", batch_ms, "");
  }
  std::printf("\n");
  for (const Sustained& kernel : sustained) {
    std::printf("%-14s %6d", kernel.kernel.c_str(), kernel.rows);
    for (const double batch_ms : batch_lengths_ms) {
      const bench::Stats& stats = batch_stats.at({kernel.kernel, batch_ms});
      std::printf(" %12.2f %5ld", stats.median_us, stats.iterations);
    }
    std::printf("\n");
  }

  std::printf(
      "\ncapas lineales con %d filas, medianas, en GFLOP/s\n%-14s %8s %8s %10s %10s %10s %10s\n",
      max_rows,
      "operacion",
      "entrada",
      "salida",
      "cpu_seq",
      "cpu_opt",
      "cpu_mt",
      "gpu_naive");
  for (const Linear& linear : {linear_qkv, linear_proj, linear_fc1, linear_fc2, linear_logits}) {
    const double flops = 2.0 * max_rows * linear.in * linear.out;
    std::printf("%-14s %8d %8d", linear.name.c_str(), linear.in, linear.out);
    for (const char* variant : {"cpu_seq", "cpu_opt", "cpu_mt", "gpu_naive"}) {
      std::printf(" %10.2f", flops / medians.at({variant, linear.name, max_rows}) / 1e3);
    }
    std::printf("\n");
  }

  std::printf(
      "\nla salida de la GPU frente a la de CPU, en todas las filas medidas\n%-14s %14s %14s\n",
      "operacion",
      "mayor valor",
      "mayor error");
  for (const Case& c : cases) {
    const Accuracy& worst = accuracy.at(c.kernel);
    std::printf("%-14s %14.4g %14.3g\n", c.kernel.c_str(), worst.largest, worst.error);
  }

  // Lo que sumarian estas operaciones dentro del modelo, que ademas tiene la
  // atencion y el KV cache: es una cuenta sobre las medianas, no una medicion.
  const std::vector<Use> prefill_uses = {{"embed", max_rows, 0, 1},
                                         {"layer_norm", max_rows, 3, 0},
                                         {"causal_conv", max_rows, 1, 0},
                                         {"linear_qkv", max_rows, 1, 0},
                                         {"linear_proj", max_rows, 1, 0},
                                         {"linear_fc1", max_rows, 1, 0},
                                         {"gelu", max_rows, 1, 0},
                                         {"linear_fc2", max_rows, 1, 0},
                                         {"add", max_rows, 3, 0},
                                         {"layer_norm", 1, 0, 1},
                                         {"linear_logits", 1, 0, 1}};
  const std::vector<Use> decode_uses = {{"embed", 1, 0, 1},
                                        {"layer_norm", 1, 3, 1},
                                        {"causal_conv", 1, 1, 0},
                                        {"linear_qkv", 1, 1, 0},
                                        {"linear_proj", 1, 1, 0},
                                        {"linear_fc1", 1, 1, 0},
                                        {"gelu", 1, 1, 0},
                                        {"linear_fc2", 1, 1, 0},
                                        {"add", 1, 3, 0},
                                        {"linear_logits", 1, 0, 1}};
  const auto total_ms = [&](const std::vector<Use>& uses, const char* variant) {
    double total_us = 0.0;
    for (const Use& use : uses) {
      const int calls = use.per_layer * config.n_layers + use.once;
      const std::string name = variant;
      double us = 0.0;
      if (name == "mejor CPU") {
        us = best_cpu(medians, use.kernel, use.rows);
      } else if (medians.count({name, use.kernel, use.rows}) > 0) {
        us = medians.at({name, use.kernel, use.rows});
      } else {
        // La operacion no tiene forma rapida: en cpu_opt es la de cpu_seq.
        us = medians.at({"cpu_seq", use.kernel, use.rows});
      }
      total_us += calls * us;
    }
    return total_us / 1e3;
  };
  int launches = 0;
  for (const Use& use : decode_uses) {
    launches += use.per_layer * config.n_layers + use.once;
  }
  std::printf(
      "\nlo que suman estas operaciones en el modelo de %d capas, sin la atencion ni el KV\n"
      "cache, en milisegundos; son %d lanzamientos por pasada\n%-28s %10s %10s %10s %10s\n",
      config.n_layers,
      launches,
      "",
      "cpu_seq",
      "cpu_opt",
      "mejor CPU",
      "gpu_naive");
  const std::string prefill_title = "prefill de " + std::to_string(max_rows) + " tokens";
  for (const auto& [title, uses] :
       {std::pair<std::string, const std::vector<Use>&>{prefill_title, prefill_uses},
        std::pair<std::string, const std::vector<Use>&>{"paso de decode", decode_uses}}) {
    std::printf("%-28s", title.c_str());
    for (const char* variant : {"cpu_seq", "cpu_opt", "mejor CPU", "gpu_naive"}) {
      std::printf(" %10.3f", total_ms(uses, variant));
    }
    std::printf("\n");
  }

  if (options.quick) {
    std::printf("aviso: --quick usa un modelo minimo con pesos al azar, no el entrenado\n");
  }
  if (!BY_BACKEND(true, false)) {
    std::printf("aviso: esto es la emulacion en CPU; sus tiempos no dicen nada de una GPU\n");
  }
  return 0;
}
