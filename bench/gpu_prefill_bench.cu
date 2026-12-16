// Cuanto tarda el prefill en la GPU, el tiempo hasta el primer token, segun el
// largo del prompt, frente al motor de CPU en un hilo y en varios. En la GPU
// cuenta todo: subir los tokens, los kernels de todas las capas y bajar los
// logits de la ultima posicion. Y en que operaciones se va ese tiempo.

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "cuda_compat.h"
#include "bench/engine_model.h"
#include "bench/gpu_accuracy.h"
#include "bench/gpu_clock.h"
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
  double gpu_us = 0.0;
  // Por operacion, sumando todas sus veces en la pasada.
  std::vector<std::pair<std::string, double>> ops;
  double profiled_us = 0.0;
};

// Corre options.runs prefills con marcas y resume, por operacion, la suma de
// todas sus veces en cada uno.
std::vector<std::pair<std::string, bench::Stats>> profile(const bench::Options& options,
                                                          engine::GpuEngine& engine,
                                                          const engine::Token* tokens,
                                                          int length) {
  std::vector<std::string> order;
  std::map<std::string, std::vector<double>> samples;
  bench::ramp_gpu(options, [&] {
    engine.prefill(tokens, length);
  });
  for (int run = -options.warmup; run < options.runs; ++run) {
    std::map<std::string, double> sums;
    for (const engine::OpTime& time : engine.profile_prefill(tokens, length)) {
      if (sums.emplace(time.op, 0.0).second && run == 0) {
        order.push_back(time.op);
      }
      sums[time.op] += time.us;
      sums["total"] += time.us;
    }
    if (run >= 0) {
      for (const auto& [op, us] : sums) {
        samples[op].push_back(us);
      }
    }
  }
  order.push_back("total");
  std::vector<std::pair<std::string, bench::Stats>> result;
  for (const std::string& op : order) {
    result.emplace_back(op, bench::summarize(samples.at(op), 1));
  }
  return result;
}

}

int main(int argc, char** argv) {
  std::string model = "models/tinystories";
  const bench::Options options = bench::parse_options(
      argc, argv, {{"--model", "CARPETA", "modelo que se mide (models/tinystories)", &model}});
  const engine::Weights weights = bench::load_model(options, model);
  const engine::Config& config = weights.config();
  const engine::CpuEngine reference(weights);
  engine::GpuEngine gpu(weights);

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

    std::vector<float> logits;
    const bench::Stats whole = bench::measure_gpu(options, [&] {
      logits = gpu.prefill(tokens.data(), length);
    });
    bench::check(
        "gpu_naive " + params, logits.data(), expected.data(), expected.size(), false, accuracy);
    report.add("gpu_naive", params, whole);
    row.gpu_us = whole.median_us;

    for (const auto& [op, stats] : profile(options, gpu, tokens.data(), length)) {
      report.add("gpu_naive_op", "op=" + op + " " + params, stats);
      if (op == "total") {
        row.profiled_us = stats.median_us;
      } else {
        row.ops.emplace_back(op, stats.median_us);
      }
    }
    rows.push_back(row);
  }

  std::printf(
      "\nmedianas en milisegundos; cpu_mt, con la cantidad de hilos que mejor anduvo\n"
      "%8s %10s %10s %10s %6s %10s %12s %12s\n",
      "tokens",
      "cpu_seq",
      "cpu_opt",
      "cpu_mt",
      "hilos",
      "gpu_naive",
      "cpu_mt/gpu",
      "gpu, us/tok");
  for (const Row& row : rows) {
    std::printf("%8d %10.3f %10.3f %10.3f %6d %10.3f %12.2f %12.1f\n",
                row.tokens,
                row.seq_us / 1e3,
                row.opt_us / 1e3,
                row.mt_us / 1e3,
                row.mt_threads,
                row.gpu_us / 1e3,
                row.mt_us / row.gpu_us,
                row.gpu_us / row.tokens);
  }

  std::printf("\nen que se va el prefill en la GPU: microsegundos sumando las %d capas\n%-18s",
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
    std::printf(" %9.1f", row.gpu_us);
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
