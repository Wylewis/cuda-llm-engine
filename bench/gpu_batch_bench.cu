// Cuanto rinde el decode cuando varias secuencias avanzan juntas: tokens por
// segundo y tiempo de cada paso segun cuantas hay, y cuanta memoria ocupan sus
// caches. Contra hacer las mismas de a una, en la GPU y en la CPU.

#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

#include "cuda_compat.h"
#include "bench/engine_model.h"
#include "bench/gpu_clock.h"
#include "bench/harness.h"
#include "src/engine/cpu_engine.h"
#include "src/engine/gpu_engine.h"
#include "src/engine/weights.h"

namespace {

struct Row {
  int batch;
  int context;
  double cpu_us;
  double single_us;
  double batch_us;
};

}

int main(int argc, char** argv) {
  std::string model = "models/tinystories";
  const bench::Options options = bench::parse_options(
      argc, argv, {{"--model", "CARPETA", "modelo que se mide (models/tinystories)", &model}});
  const engine::Weights weights = bench::load_model(options, model);
  const engine::Config& config = weights.config();
  const engine::CpuEngine cpu(weights, engine::LinearKernel::Fast);
  engine::GpuEngine gpu(weights);
  const std::vector<int> batches =
      options.quick ? std::vector<int>{1, 4} : std::vector<int>{1, 2, 4, 8, 16, 32, 64, 128};
  const std::vector<int> contexts = {config.context / 8, config.context - 1};
  const std::vector<engine::Token> tokens =
      bench::sample_tokens(config.context, config.vocab_size, 7);

  bench::Report report("gpu_batch",
                       "cuanto rinde el decode de varias secuencias en un mismo paso",
                       options,
                       bench::gpu_environment());
  bench::describe_model(config);
  std::vector<Row> rows;
  for (const int context : contexts) {
    bench::DecodeStep cpu_step(cpu, tokens, context);
    const bench::Stats one = bench::measure_cpu(options, [&] {
      cpu_step.run();
    });
    report.add("cpu_opt", "batch=1 context=" + std::to_string(context), one);
    for (const int batch : batches) {
      const std::string params =
          "batch=" + std::to_string(batch) + " context=" + std::to_string(context);
      std::vector<engine::GpuCache> caches;
      for (int i = 0; i < batch; ++i) {
        caches.push_back(gpu.new_cache());
        gpu.prefill(tokens.data(), context, caches.back());
      }
      std::vector<engine::BatchEntry> entries;
      for (int i = 0; i < batch; ++i) {
        const std::size_t at = static_cast<std::size_t>((context + 7 * i) % config.context);
        entries.push_back({&caches[static_cast<std::size_t>(i)], tokens[at], {1.f, 0, 0.9f}, 0.5f});
      }
      const auto rewind = [&] {
        for (engine::GpuCache& cache : caches) {
          cache.rewind(context);
        }
      };
      // De a una, cada una con su paso y su eleccion en la GPU.
      const bench::Stats single = bench::measure_gpu(options, [&] {
        rewind();
        for (const engine::BatchEntry& entry : entries) {
          gpu.prefill_and_choose(&entry.token, 1, *entry.cache, entry.sampling, entry.u);
        }
      });
      report.add("gpu_one_by_one", params, single);
      const bench::Stats together = bench::measure_gpu(options, [&] {
        rewind();
        gpu.decode_batch(entries);
      });
      report.add("gpu_batch", params, together);
      rows.push_back({batch, context, one.median_us, single.median_us, together.median_us});
    }
  }

  const double cache_mb = engine::GpuCache::bytes(config) / 1e6;
  std::printf(
      "\nmedianas; la CPU y la GPU de a una hacen un paso por secuencia\n"
      "%8s %9s %10s %12s %12s %12s %12s %10s\n",
      "lote",
      "contexto",
      "paso, ms",
      "lote, tok/s",
      "una, tok/s",
      "cpu, tok/s",
      "lote/una",
      "caches, MB");
  for (const Row& row : rows) {
    std::printf("%8d %9d %10.3f %12.0f %12.0f %12.0f %12.2f %10.1f\n",
                row.batch,
                row.context,
                row.batch_us / 1e3,
                1e6 * row.batch / row.batch_us,
                1e6 * row.batch / row.single_us,
                1e6 / row.cpu_us,
                row.single_us / row.batch_us,
                cache_mb * row.batch);
  }
  if (options.quick) {
    std::printf("aviso: --quick usa un modelo minimo con pesos al azar, no el entrenado\n");
  }
  if (!BY_BACKEND(true, false)) {
    std::printf("aviso: esto es la emulacion en CPU; sus tiempos no dicen nada de una GPU\n");
  }
  return 0;
}
