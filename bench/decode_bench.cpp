// Cuanto cuesta generar un token segun cuantos hay ya en el contexto: con el
// KV cache (un paso de decode), sin el (recalcular la secuencia entera) y con
// el KV cache y una ventana deslizante.

#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

#include "bench/engine_model.h"
#include "bench/harness.h"
#include "src/engine/cpu_engine.h"
#include "src/engine/weights.h"

namespace {

struct Row {
  std::string variant;
  int context;
  double cache_us;
  double no_cache_us;
  double window_us;
};

}

int main(int argc, char** argv) {
  std::string model = "models/tinystories";
  const bench::Options options = bench::parse_options(
      argc, argv, {{"--model", "CARPETA", "modelo que se mide (models/tinystories)", &model}});
  const engine::Weights weights = bench::load_model(options, model);
  const engine::Config& config = weights.config();
  const int window = options.quick ? 8 : 64;
  const engine::Weights windowed_weights = weights.with_window(window);
  const engine::CpuEngine reference(weights);

  // El ultimo contexto deja lugar para un token mas, el que se genera.
  std::vector<int> contexts;
  for (const int context : {1, 8, 32, 64, 128, 256, 512, 1024, 2048}) {
    if (context < config.context) {
      contexts.push_back(context);
    }
  }
  contexts.push_back(config.context - 1);
  const std::vector<engine::Token> tokens =
      bench::sample_tokens(config.context, config.vocab_size, 7);

  bench::Report report("decode",
                       "cuanto cuesta generar un token segun el contexto, con y sin KV cache",
                       options,
                       bench::host_environment());
  bench::describe_model(config);

  std::vector<Row> rows;
  for (const int context : contexts) {
    const std::string params = "context=" + std::to_string(context);
    // Los logits de recalcular la secuencia con la version de referencia: lo
    // que tiene que dar cada version, con cache y sin el.
    const std::vector<float> full = reference.forward(tokens.data(), context + 1);
    const std::vector<float> expected(full.end() - config.vocab_size, full.end());

    for (const bench::EngineKind& kind : bench::ENGINE_KINDS) {
      const std::string variant = kind.variant;
      const engine::CpuEngine engine(weights, kind.linear);
      const engine::CpuEngine windowed_engine(windowed_weights, kind.linear);

      bench::DecodeStep step(engine, tokens, context);
      std::vector<float> logits;
      const bench::Stats cached = bench::measure_cpu(options, [&] {
        logits = step.run();
      });

      engine::Cache scratch = engine.new_cache();
      std::vector<float> recomputed;
      const bench::Stats uncached = bench::measure_cpu(options, [&] {
        bench::reset(scratch);
        recomputed = engine.prefill(tokens.data(), context + 1, scratch);
      });

      bench::DecodeStep windowed_step(windowed_engine, tokens, context);
      std::vector<float> windowed_logits;
      const bench::Stats windowed = bench::measure_cpu(options, [&] {
        windowed_logits = windowed_step.run();
      });

      // En la misma corrida: con y sin cache salen los logits de la
      // referencia, y la ventana no cambia nada mientras el contexto entra en
      // ella.
      if (logits != expected || recomputed != expected) {
        std::fprintf(stderr,
                     "%s %s: los logits no son los de recalcular con la referencia\n",
                     kind.variant,
                     params.c_str());
        return 1;
      }
      if (context < window && windowed_logits != expected) {
        std::fprintf(stderr,
                     "%s %s: la ventana cambio los logits antes de recortar\n",
                     kind.variant,
                     params.c_str());
        return 1;
      }

      report.add(variant, params, cached);
      report.add(variant + "_no_cache", params, uncached);
      report.add(variant + "_window" + std::to_string(window), params, windowed);
      rows.push_back({variant, context, cached.median_us, uncached.median_us, windowed.median_us});
    }
  }

  std::printf("\nmedianas, en ms por token generado\n%-10s %10s %12s %12s %18s %14s\n",
              "version",
              "contexto",
              "con cache",
              "sin cache",
              "veces mas rapido",
              "con ventana");
  for (const Row& row : rows) {
    std::printf("%-10s %10d %12.3f %12.3f %18.1f %14.3f\n",
                row.variant.c_str(),
                row.context,
                row.cache_us / 1e3,
                row.no_cache_us / 1e3,
                row.no_cache_us / row.cache_us,
                row.window_us / 1e3);
  }
  std::printf("la ventana es de %d tokens\n", window);
  if (options.quick) {
    std::printf("aviso: --quick usa un modelo minimo con pesos al azar, no el entrenado\n");
  }
  return 0;
}
