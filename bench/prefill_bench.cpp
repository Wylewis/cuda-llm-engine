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
  double seq_us;
  double opt_us;
};

int main(int argc, char** argv) {
  std::string model = "models/tinystories";
  const bench::Options options = bench::parse_options(
      argc, argv, {{"--model", "CARPETA", "modelo que se mide (models/tinystories)", &model}});
  const engine::Weights weights = bench::load_model(options, model);
  const engine::Config& config = weights.config();
  const engine::CpuEngine reference(weights);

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
  for (const int length : lengths) {
    // Los logits del forward completo: lo que tiene que dar cada version.
    const std::vector<float> full = reference.forward(tokens.data(), length);
    const std::vector<float> expected(full.end() - config.vocab_size, full.end());

    Row row{length, 0.0, 0.0};
    for (const bench::EngineKind& kind : bench::ENGINE_KINDS) {
      const engine::CpuEngine engine(weights, kind.linear);
      engine::Cache cache = engine.new_cache();
      std::vector<float> logits;
      const bench::Stats stats = bench::measure_cpu(options, [&] {
        bench::reset(cache);
        logits = engine.prefill(tokens.data(), length, cache);
      });
      if (logits != expected) {
        std::fprintf(stderr,
                     "%s tokens=%d: el prefill no da los logits del forward\n",
                     kind.variant,
                     length);
        return 1;
      }
      report.add(kind.variant, "tokens=" + std::to_string(length), stats);
      (kind.linear == engine::LinearKernel::Fast ? row.opt_us : row.seq_us) = stats.median_us;
    }
    rows.push_back(row);
  }

  std::printf("\nmedianas\n%8s %14s %14s %18s %16s %16s\n",
              "tokens",
              "cpu_seq, ms",
              "cpu_opt, ms",
              "veces mas rapido",
              "cpu_seq, ms/tok",
              "cpu_opt, ms/tok");
  for (const Row& row : rows) {
    std::printf("%8d %14.2f %14.2f %18.2f %16.3f %16.3f\n",
                row.tokens,
                row.seq_us / 1e3,
                row.opt_us / 1e3,
                row.seq_us / row.opt_us,
                row.seq_us / 1e3 / row.tokens,
                row.opt_us / 1e3 / row.tokens);
  }
  if (options.quick) {
    std::printf("aviso: --quick usa un modelo minimo con pesos al azar, no el entrenado\n");
  }
  return 0;
}
