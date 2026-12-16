// Cuanto cuesta generar un token en la GPU segun cuantos ya hay en el contexto:
// con el KV cache, recalculando la secuencia entera y con una ventana de
// atencion. La CPU se mide en un hilo, que es como mejor hace un paso de una
// sola secuencia (docs/bitacora.md, entrada 10). Y en que operaciones se va el
// paso de la GPU.

#include <cstddef>
#include <cstdio>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "cuda_compat.h"
#include "bench/engine_model.h"
#include "bench/gpu_accuracy.h"
#include "bench/gpu_clock.h"
#include "bench/gpu_profile.h"
#include "bench/gpu_versions.h"

#include "bench/harness.h"
#include "src/engine/cpu_engine.h"
#include "src/engine/gpu_engine.h"
#include "src/engine/weights.h"

namespace {

struct Row {
  int context;
  double cpu_us;
  std::vector<double> gpu_us;  // una por version, la ultima es la optimizada
  double no_cache_us;
  double window_us;
  std::vector<std::pair<std::string, double>> ops;
};

// Un paso que se puede repetir desde la misma posicion. Solo el primero ve el
// historial de la convolucion que corresponde: es el que da `first`.
class GpuDecodeStep {
 public:
  GpuDecodeStep(engine::GpuEngine& engine, const std::vector<engine::Token>& tokens, int context)
      : engine_(engine),
        cache_(engine.new_cache()),
        next_(tokens[static_cast<std::size_t>(context)]),
        context_(context) {
    engine_.prefill(tokens.data(), context, cache_);
    first = engine_.decode_step(next_, cache_);
  }

  void run() {
    cache_.rewind(context_);
    engine_.decode_step(next_, cache_);
  }

  std::vector<engine::OpTime> profile() {
    cache_.rewind(context_);
    return engine_.profile(&next_, 1, cache_);
  }

  std::vector<float> first;

 private:
  engine::GpuEngine& engine_;
  engine::GpuCache cache_;
  engine::Token next_;
  int context_;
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
  const engine::CpuEngine fast(weights, engine::LinearKernel::Fast);
  const std::vector<bench::GpuVersion> versions = bench::gpu_versions(options.quick);
  std::vector<std::unique_ptr<engine::GpuEngine>> engines;
  for (const bench::GpuVersion& version : versions) {
    engines.push_back(std::make_unique<engine::GpuEngine>(weights, version.kernels));
  }
  engine::GpuEngine& optimized = *engines.back();
  engine::GpuEngine windowed_gpu(windowed_weights);

  // El ultimo contexto deja lugar para un token mas, el que se genera.
  std::vector<int> contexts;
  for (const int context : {1, 8, 32, 64, 128, 256, 512, 1024, 2048}) {
    if (context < config.context) {
      contexts.push_back(context);
    }
  }
  if (options.quick) {
    contexts = {1};
  }
  contexts.push_back(config.context - 1);
  const std::vector<engine::Token> tokens =
      bench::sample_tokens(config.context, config.vocab_size, 7);

  bench::Report report("gpu_decode",
                       "cuanto cuesta generar un token en la GPU, con y sin KV cache",
                       options,
                       bench::gpu_environment());
  bench::describe_model(config);

  bench::Accuracy accuracy;
  std::vector<Row> rows;
  for (const int context : contexts) {
    const std::string params = "context=" + std::to_string(context);
    const std::vector<float> full = reference.forward(tokens.data(), context + 1);
    const std::vector<float> expected(full.end() - config.vocab_size, full.end());
    const auto check = [&](const std::string& what, const std::vector<float>& logits) {
      bench::check(
          what + " " + params, logits.data(), expected.data(), expected.size(), false, accuracy);
    };
    Row row{};
    row.context = context;

    bench::DecodeStep cpu_step(fast, tokens, context);
    const bench::Stats cpu = bench::measure_cpu(options, [&] {
      cpu_step.run();
    });
    report.add("cpu_opt", params, cpu);
    row.cpu_us = cpu.median_us;

    for (std::size_t index = 0; index < versions.size(); ++index) {
      engine::GpuEngine& gpu = *engines[index];
      const std::string& variant = versions[index].variant;
      const bool last = index + 1 == versions.size();
      GpuDecodeStep step(gpu, tokens, context);
      check(variant, step.first);
      const bench::Stats cached = bench::measure_gpu(options, [&] {
        step.run();
      });
      report.add(variant, params, cached);
      row.gpu_us.push_back(cached.median_us);

      const bench::OpStats ops = bench::profile_ops(
          options,
          [&] {
            step.run();
          },
          [&] {
            return step.profile();
          });
      for (const auto& [op, stats] : ops) {
        report.add(variant + "_op", "op=" + op + " " + params, stats);
        if (last) {
          row.ops.emplace_back(op, stats.median_us);
        }
      }
    }

    engine::GpuCache scratch = optimized.new_cache();
    std::vector<float> recomputed;
    const bench::Stats uncached = bench::measure_gpu(options, [&] {
      scratch.rewind(0);
      recomputed = optimized.prefill(tokens.data(), context + 1, scratch);
    });
    check("gpu_opt_no_cache", recomputed);
    report.add("gpu_opt_no_cache", params, uncached);
    row.no_cache_us = uncached.median_us;

    GpuDecodeStep windowed_step(windowed_gpu, tokens, context);
    if (context < window) {
      check("gpu_opt_window", windowed_step.first);
    }
    const bench::Stats windowed = bench::measure_gpu(options, [&] {
      windowed_step.run();
    });
    report.add("gpu_opt_window" + std::to_string(window), params, windowed);
    row.window_us = windowed.median_us;
    rows.push_back(row);
  }

  std::printf("\nmedianas, en ms por token generado\n%10s %10s", "contexto", "cpu_opt");
  for (const bench::GpuVersion& version : versions) {
    std::printf(" %14s", version.variant.c_str());
  }
  std::printf(" %10s %12s %12s\n", "cpu/opt", "sin cache", "con ventana");
  for (const Row& row : rows) {
    std::printf("%10d %10.3f", row.context, row.cpu_us / 1e3);
    for (const double us : row.gpu_us) {
      std::printf(" %14.3f", us / 1e3);
    }
    std::printf(" %10.2f %12.3f %12.3f\n",
                row.cpu_us / row.gpu_us.back(),
                row.no_cache_us / 1e3,
                row.window_us / 1e3);
  }
  std::printf(
      "la ventana es de %d tokens\n\nen que se va el paso de gpu_opt: microsegundos sumando las %d "
      "capas\n"
      "%-18s",
      window,
      config.n_layers,
      "operacion");
  for (const Row& row : rows) {
    std::printf(" %9d", row.context);
  }
  std::printf("\n");
  for (std::size_t i = 0; i < rows.front().ops.size(); ++i) {
    std::printf("%-18s", rows.front().ops[i].first.c_str());
    for (const Row& row : rows) {
      std::printf(" %9.1f", row.ops[i].second);
    }
    std::printf("\n");
  }
  std::printf("\nmayor diferencia con los logits de la CPU: %.3g, sobre valores de hasta %.3g\n",
              accuracy.error,
              accuracy.largest);
  if (options.quick) {
    std::printf("aviso: --quick usa un modelo minimo con pesos al azar, no el entrenado\n");
  }
  if (!BY_BACKEND(true, false)) {
    std::printf("aviso: esto es la emulacion en CPU; sus tiempos no dicen nada de una GPU\n");
  }
  return 0;
}
