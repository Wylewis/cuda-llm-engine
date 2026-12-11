// Cuanto tarda el prefill, el tiempo hasta el primer token, segun el largo del
// prompt: procesar el prompt entero, llenar el KV cache y calcular los logits
// de su ultima posicion.

#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

#include "bench/engine_model.h"
#include "bench/harness.h"
#include "src/engine/cpu_engine.h"
#include "src/engine/weights.h"

struct Row {
  int tokens;
  double us;
};

int main(int argc, char** argv) {
  std::string model = "models/tinystories";
  const bench::Options options = bench::parse_options(
      argc, argv, {{"--model", "CARPETA", "modelo que se mide (models/tinystories)", &model}});
  const engine::Weights weights = bench::load_model(options, model);
  const engine::Config& config = weights.config();
  const engine::CpuEngine engine(weights);

  std::vector<int> lengths;
  for (const int length : {1, 8, 32, 64, 128, 256, 512, 1024, 2048}) {
    if (length <= config.context) {
      lengths.push_back(length);
    }
  }
  const std::vector<engine::Token> tokens =
      bench::sample_tokens(config.context, config.vocab_size, 7);

  bench::Report report("prefill",
                       "cuanto tarda el prefill segun el largo del prompt",
                       options,
                       bench::host_environment());
  bench::describe_model(config);

  std::vector<Row> rows;
  engine::Cache cache = engine.new_cache();
  for (const int length : lengths) {
    std::vector<float> logits;
    const bench::Stats stats = bench::measure_cpu(options, [&] {
      bench::reset(cache);
      logits = engine.prefill(tokens.data(), length, cache);
    });

    // En la misma corrida: el prefill da los logits del forward completo.
    const std::vector<float> full = engine.forward(tokens.data(), length);
    const std::vector<float> last(full.end() - config.vocab_size, full.end());
    if (logits != last) {
      std::fprintf(stderr, "tokens=%d: el prefill no da los logits del forward\n", length);
      return 1;
    }

    report.add("cpu_seq", "tokens=" + std::to_string(length), stats);
    rows.push_back({length, stats.median_us});
  }

  std::printf(
      "\nmedianas\n%8s %12s %16s %20s\n", "tokens", "ms", "ms por token", "tokens por segundo");
  for (const Row& row : rows) {
    std::printf("%8d %12.2f %16.3f %20.0f\n",
                row.tokens,
                row.us / 1e3,
                row.us / 1e3 / row.tokens,
                1e6 * row.tokens / row.us);
  }
  if (options.quick) {
    std::printf("aviso: --quick usa un modelo minimo con pesos al azar, no el entrenado\n");
  }
  return 0;
}
