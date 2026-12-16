// Cuanto tarda el prefill en la GPU, el tiempo hasta el primer token, segun el
// largo del prompt, frente al motor de CPU en un hilo y en varios. En la GPU
// cuenta todo: subir los tokens, los kernels de todas las capas y bajar los
// logits de la ultima posicion. Y en que operaciones se va ese tiempo.

#include <algorithm>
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
  int tokens = 0;
  double seq_us = 0.0;
  double opt_us = 0.0;
  double mt_us = 0.0;  // con la cantidad de hilos que mejor anduvo
  int mt_threads = 1;
  std::vector<double> gpu_us;  // una por version, la ultima es la optimizada
  // Por operacion, sumando todas sus veces en la pasada.
  std::vector<std::pair<std::string, double>> ops;
  double profiled_us = 0.0;
};

}

int main(int argc, char** argv) {
  std::string model = "models/tinystories";
  const bench::Options options = bench::parse_options(
      argc, argv, {{"--model", "CARPETA", "modelo que se mide (models/tinystories)", &model}});
  const engine::Weights weights = bench::load_model(options, model);
  const engine::Config& config = weights.config();
  const engine::CpuEngine reference(weights);
  const std::vector<bench::GpuVersion> versions = bench::gpu_versions(options.quick);
  std::vector<std::unique_ptr<engine::GpuEngine>> engines;
  for (const bench::GpuVersion& version : versions) {
    engines.push_back(std::make_unique<engine::GpuEngine>(weights, version.kernels));
  }

  std::vector<int> lengths;
  for (const int length : {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048}) {
    if (length <= config.context) {
      lengths.push_back(length);
    }
  }
  if (options.quick) {
    lengths = {1, config.context};
  }
  const std::vector<engine::Token> tokens =
      bench::sample_tokens(config.context, config.vocab_size, 7);

  bench::Report report("gpu_prefill",
                       "cuanto tarda el prefill en la GPU frente a la CPU y en que se va",
                       options,
                       bench::gpu_environment());
  bench::describe_model(config);

  bench::Accuracy accuracy;
  std::vector<Row> rows;
  for (const int length : lengths) {
    Row row;
    row.tokens = length;
    const std::string params = "tokens=" + std::to_string(length);

    std::vector<float> expected;
    engine::Cache cache = reference.new_cache();
    const bench::Stats seq = bench::measure_cpu(options, [&] {
      bench::reset(cache);
      expected = reference.prefill(tokens.data(), length, cache);
    });
    report.add("cpu_seq", params, seq);
    row.seq_us = seq.median_us;

    for (const int threads : bench::thread_counts(options)) {
      const engine::CpuEngine engine(weights, engine::LinearKernel::Fast, threads);
      std::vector<float> logits;
      const bench::Stats stats = bench::measure_cpu(options, [&] {
        bench::reset(cache);
        logits = engine.prefill(tokens.data(), length, cache);
      });
      if (logits != expected) {
        std::fprintf(
            stderr, "%s threads=%d: no da los logits de cpu_seq\n", params.c_str(), threads);
        return 1;
      }
      if (threads == 1) {
        report.add("cpu_opt", params, stats);
        row.opt_us = stats.median_us;
      } else {
        report.add("cpu_mt", params + " threads=" + std::to_string(threads), stats);
      }
      if (row.mt_us == 0.0 || stats.median_us < row.mt_us) {
        row.mt_us = stats.median_us;
        row.mt_threads = threads;
      }
    }

    for (std::size_t index = 0; index < versions.size(); ++index) {
      engine::GpuEngine& gpu = *engines[index];
      const std::string& variant = versions[index].variant;
      const bool last = index + 1 == versions.size();
      std::vector<float> logits;
      engine::GpuCache gpu_cache = gpu.new_cache();
      const bench::Stats whole = bench::measure_gpu(options, [&] {
        gpu_cache.rewind(0);
        logits = gpu.prefill(tokens.data(), length, gpu_cache);
      });
      bench::check(
          variant + " " + params, logits.data(), expected.data(), expected.size(), false, accuracy);
      report.add(variant, params, whole);
      row.gpu_us.push_back(whole.median_us);

      const bench::OpStats ops = bench::profile_ops(
          options,
          [&] {
            gpu_cache.rewind(0);
            gpu.prefill(tokens.data(), length, gpu_cache);
          },
          [&] {
            gpu_cache.rewind(0);
            return gpu.profile(tokens.data(), length, gpu_cache);
          });
      for (const auto& [op, stats] : ops) {
        report.add(variant + "_op", "op=" + op + " " + params, stats);
        if (!last) {
          continue;  // la tabla del final es la de la version optimizada
        }
        if (op == "total") {
          row.profiled_us = stats.median_us;
        } else {
          row.ops.emplace_back(op, stats.median_us);
        }
      }
    }
    rows.push_back(row);
  }

  std::printf(
      "\nmedianas en milisegundos; cpu_mt, con la cantidad de hilos que mejor anduvo\n"
      "%8s %10s %10s %10s %6s",
      "tokens",
      "cpu_seq",
      "cpu_opt",
      "cpu_mt",
      "hilos");
  for (const bench::GpuVersion& version : versions) {
    std::printf(" %14s", version.variant.c_str());
  }
  std::printf(" %10s %10s\n", "naive/opt", "cpu/opt");
  for (const Row& row : rows) {
    std::printf("%8d %10.3f %10.3f %10.3f %6d",
                row.tokens,
                row.seq_us / 1e3,
                row.opt_us / 1e3,
                row.mt_us / 1e3,
                row.mt_threads);
    for (const double us : row.gpu_us) {
      std::printf(" %14.3f", us / 1e3);
    }
    std::printf(
        " %10.2f %10.2f\n", row.gpu_us.front() / row.gpu_us.back(), row.mt_us / row.gpu_us.back());
  }

  std::printf("\nen que se va el prefill de gpu_opt: microsegundos sumando las %d capas\n%-18s",
              config.n_layers,
              "operacion");
  for (const Row& row : rows) {
    std::printf(" %9d", row.tokens);
  }
  std::printf("\n");
  for (std::size_t i = 0; i < rows.front().ops.size(); ++i) {
    std::printf("%-18s", rows.front().ops[i].first.c_str());
    for (const Row& row : rows) {
      std::printf(" %9.1f", row.ops[i].second);
    }
    std::printf("\n");
  }
  std::printf("%-18s", "con marcas");
  for (const Row& row : rows) {
    std::printf(" %9.1f", row.profiled_us);
  }
  std::printf("\n%-18s", "sin marcas");
  for (const Row& row : rows) {
    std::printf(" %9.1f", row.gpu_us.back());
  }
  std::printf("\n\nmayor diferencia con los logits de la CPU: %.3g, sobre valores de hasta %.3g\n",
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
