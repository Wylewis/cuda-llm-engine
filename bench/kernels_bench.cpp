// Cuanto tarda cada operacion del motor en un hilo de CPU, con los tamanos que
// usa el modelo, y que parte de un prefill y de un paso de decode se lleva
// cada una. Las operaciones trabajan sobre los pesos de la primera capa y
// sobre datos que salen de ellos, para que los valores sean los de verdad.

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "bench/engine_model.h"
#include "bench/harness.h"
#include "src/engine/cpu_engine.h"
#include "src/engine/cpu_kernels.h"
#include "src/engine/weights.h"

namespace {

namespace cpu = engine::cpu;

// Cuantas veces llama el modelo a una operacion: `per_layer` en cada capa y
// `once` fuera de ellas, sobre `rows` filas.
struct Use {
  std::string kernel;
  int rows;
  int per_layer;
  int once;
};

using Medians = std::map<std::pair<std::string, int>, double>;

// Suma las operaciones de `uses` y muestra que parte se lleva cada una.
double print_breakdown(const char* title,
                       const std::vector<Use>& uses,
                       const Medians& medians,
                       int layers,
                       double whole_us) {
  double total_us = 0.0;
  for (const Use& use : uses) {
    total_us += (use.per_layer * layers + use.once) * medians.at({use.kernel, use.rows});
  }
  std::printf(
      "\n%s\n%-16s %8s %8s %12s %8s\n", title, "operacion", "filas", "veces", "ms", "parte");
  for (const Use& use : uses) {
    const int calls = use.per_layer * layers + use.once;
    const double us = calls * medians.at({use.kernel, use.rows});
    std::printf("%-16s %8d %8d %12.4f %7.1f%%\n",
                use.kernel.c_str(),
                use.rows,
                calls,
                us / 1e3,
                100.0 * us / total_us);
  }
  std::printf("%-16s %8s %8s %12.4f\n", "suma", "", "", total_us / 1e3);
  std::printf("%-16s %8s %8s %12.4f   la suma es %+.1f%% respecto de lo medido entero\n",
              "medido entero",
              "",
              "",
              whole_us / 1e3,
              100.0 * (total_us - whole_us) / whole_us);
  return total_us;
}

}

int main(int argc, char** argv) {
  std::string model = "models/tinystories";
  const bench::Options options = bench::parse_options(
      argc, argv, {{"--model", "CARPETA", "modelo que se mide (models/tinystories)", &model}});
  const engine::Weights weights = bench::load_model(options, model);
  const engine::Config& config = weights.config();
  const engine::LayerWeights& layer = weights.layer(0);
  const engine::CpuEngine engine(weights);

  const int d = config.d_model;
  const int vocab = config.vocab_size;
  const int heads = config.n_heads;
  const int head_dim = config.head_dim();
  const int width = config.conv_width;
  const int max_rows = config.context;
  const std::size_t cells = static_cast<std::size_t>(max_rows) * d;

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
  std::vector<float> history(static_cast<std::size_t>(width - 1) * d, 0.f);
  std::vector<float> qkv(3 * cells);
  std::vector<float> keys(cells);
  std::vector<float> values(cells);
  std::vector<float> mixed(cells);
  std::vector<float> hidden(4 * cells);
  std::vector<float> activated(4 * cells);
  std::vector<float> out(4 * cells);
  std::vector<float> sum(cells, 0.f);
  std::vector<float> logits(static_cast<std::size_t>(max_rows) * vocab);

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

  bench::Report report("kernels",
                       "cuanto tarda cada operacion del motor, con los tamanos del modelo",
                       options,
                       bench::host_environment());
  bench::describe_model(config);

  Medians medians;
  for (const int rows : row_counts) {
    const std::size_t row_cells = static_cast<std::size_t>(rows) * d;
    const std::vector<std::pair<std::string, std::function<void()>>> kernels = {
        {"embed",
         [&] {
           cpu::embed(tokens.data(), 0, weights.tok_emb(), weights.pos_emb(), out.data(), rows, d);
         }},
        {"layer_norm",
         [&] {
           cpu::layer_norm(x.data(), layer.ln1_weight, layer.ln1_bias, out.data(), rows, d);
         }},
        {"causal_conv",
         [&] {
           cpu::causal_conv(normed.data(),
                            history.data(),
                            layer.conv_weight,
                            layer.conv_bias,
                            out.data(),
                            rows,
                            d,
                            width);
         }},
        {"linear_qkv",
         [&] {
           cpu::linear(normed.data(), layer.qkv_weight, layer.qkv_bias, out.data(), rows, d, 3 * d);
         }},
        {"store_kv",
         [&] {
           cpu::store_keys_values(
               qkv.data(), keys.data(), values.data(), rows, 0, heads, head_dim, max_rows);
         }},
        // Las `rows` primeras posiciones, cada una sobre las claves que ya vio: el prefill.
        {"attention",
         [&] {
           cpu::attention(qkv.data(),
                          3 * d,
                          keys.data(),
                          values.data(),
                          out.data(),
                          rows,
                          0,
                          heads,
                          head_dim,
                          max_rows,
                          0);
         }},
        // Una sola consulta, la de la posicion rows - 1, sobre `rows` claves: el decode.
        {"attention_step",
         [&] {
           cpu::attention(qkv.data() + (row_cells - static_cast<std::size_t>(d)) * 3,
                          3 * d,
                          keys.data(),
                          values.data(),
                          out.data(),
                          1,
                          rows - 1,
                          heads,
                          head_dim,
                          max_rows,
                          0);
         }},
        {"linear_proj",
         [&] {
           cpu::linear(mixed.data(), layer.proj_weight, layer.proj_bias, out.data(), rows, d, d);
         }},
        {"linear_fc1",
         [&] {
           cpu::linear(normed.data(), layer.fc1_weight, layer.fc1_bias, out.data(), rows, d, 4 * d);
         }},
        // La GELU trabaja en el lugar: cada vez se le devuelve su entrada. Esa
        // copia va dentro del tiempo.
        {"gelu",
         [&] {
           std::memcpy(out.data(), hidden.data(), 4 * row_cells * sizeof(float));
           cpu::gelu(out.data(), 4 * row_cells);
         }},
        {"linear_fc2",
         [&] {
           cpu::linear(
               activated.data(), layer.fc2_weight, layer.fc2_bias, out.data(), rows, 4 * d, d);
         }},
        {"add",
         [&] {
           cpu::add(sum.data(), x.data(), row_cells);
         }},
        {"linear_logits",
         [&] {
           cpu::linear(normed.data(), weights.tok_emb(), nullptr, logits.data(), rows, d, vocab);
         }},
    };
    for (const auto& [name, run] : kernels) {
      const bench::Stats stats = bench::measure_cpu(options, run);
      report.add("cpu_seq", "kernel=" + name + " rows=" + std::to_string(rows), stats);
      medians[{name, rows}] = stats.median_us;
    }
  }

  // El modelo entero, para comparar con la suma de sus operaciones.
  engine::Cache cache = engine.new_cache();
  const bench::Stats prefill = bench::measure_cpu(options, [&] {
    bench::reset(cache);
    engine.prefill(tokens.data(), max_rows, cache);
  });
  report.add("cpu_seq", "kernel=model_prefill rows=" + std::to_string(max_rows), prefill);
  bench::DecodeStep step(engine, tokens, max_rows - 1);
  const bench::Stats decode = bench::measure_cpu(options, [&] {
    step.run();
  });
  report.add("cpu_seq", "kernel=model_decode_step rows=" + std::to_string(max_rows), decode);

  std::printf("\ncapas lineales con %d filas, medianas\n%-16s %10s %10s %12s\n",
              max_rows,
              "operacion",
              "entrada",
              "salida",
              "GFLOP/s");
  const std::vector<std::pair<std::string, std::pair<int, int>>> linears = {
      {"linear_qkv", {d, 3 * d}},
      {"linear_proj", {d, d}},
      {"linear_fc1", {d, 4 * d}},
      {"linear_fc2", {4 * d, d}},
      {"linear_logits", {d, vocab}},
  };
  for (const auto& [name, shape] : linears) {
    const double flops = 2.0 * max_rows * shape.first * shape.second;
    std::printf("%-16s %10d %10d %12.2f\n",
                name.c_str(),
                shape.first,
                shape.second,
                flops / medians.at({name, max_rows}) / 1e3);
  }

  const std::string prefill_title = "prefill de " + std::to_string(max_rows) + " tokens";
  print_breakdown(prefill_title.c_str(),
                  {{"embed", max_rows, 0, 1},
                   {"layer_norm", max_rows, 3, 0},
                   {"causal_conv", max_rows, 1, 0},
                   {"linear_qkv", max_rows, 1, 0},
                   {"store_kv", max_rows, 1, 0},
                   {"attention", max_rows, 1, 0},
                   {"linear_proj", max_rows, 1, 0},
                   {"linear_fc1", max_rows, 1, 0},
                   {"gelu", max_rows, 1, 0},
                   {"linear_fc2", max_rows, 1, 0},
                   {"add", max_rows, 3, 0},
                   {"layer_norm", 1, 0, 1},
                   {"linear_logits", 1, 0, 1}},
                  medians,
                  config.n_layers,
                  prefill.median_us);
  const std::string decode_title =
      "paso de decode con " + std::to_string(max_rows - 1) + " tokens de contexto";
  print_breakdown(decode_title.c_str(),
                  {{"embed", 1, 0, 1},
                   {"layer_norm", 1, 3, 1},
                   {"causal_conv", 1, 1, 0},
                   {"linear_qkv", 1, 1, 0},
                   {"store_kv", 1, 1, 0},
                   {"attention_step", max_rows, 1, 0},
                   {"linear_proj", 1, 1, 0},
                   {"linear_fc1", 1, 1, 0},
                   {"gelu", 1, 1, 0},
                   {"linear_fc2", 1, 1, 0},
                   {"add", 1, 3, 0},
                   {"linear_logits", 1, 0, 1}},
                  medians,
                  config.n_layers,
                  decode.median_us);
  if (options.quick) {
    std::printf("aviso: --quick usa un modelo minimo con pesos al azar, no el entrenado\n");
  }
  return 0;
}
