// Los modelos grandes del enunciado, que no se entrenan: cuanto tardan el
// prefill y un paso de decode en la GPU y en la CPU segun el largo, la ventana,
// el tamano del modelo y cuantas secuencias van juntas.
//
// Sin --model los pesos se crean aqui mismo. Con --model se usan los que
// exporto PyTorch, que es lo que hace falta para comparar tiempos con el.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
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

using engine::Config;
using engine::GpuKernels;
using engine::Token;
using engine::Weights;

// Lo que se mide de un modelo. Los que quedan vacios no se miden.
struct Plan {
  std::vector<int> prompts;   // tokens de cada prefill
  std::vector<int> contexts;  // tokens que ya hay en cada paso de decode
  std::vector<int> batches;   // secuencias por paso, con el ultimo contexto
  bool naive = false;         // tambien la primera version de GPU
};

// Una linea de la tabla del final.
struct Row {
  Row(std::string what, std::string params, int tokens)
      : what(std::move(what)), params(std::move(params)), tokens(tokens) {
  }

  std::string what;
  std::string params;
  int tokens;  // los que procesa la operacion
  double cpu_us = 0.0;
  std::string cpu;  // cual de las formas de CPU fue la mas rapida
  double naive_us = 0.0;
  double gpu_us = 0.0;
};

std::string describe(const Config& config) {
  return "d_model=" + std::to_string(config.d_model) +
         " layers=" + std::to_string(config.n_layers) + " window=" + std::to_string(config.window);
}

class ScaleBench {
 public:
  // Con `gpu_only` la CPU no se mide: solo calcula los logits con que se
  // compara la GPU.
  ScaleBench(const bench::Options& options, bench::Report& report, int seq_runs, bool gpu_only)
      : options_(options), report_(report), seq_runs_(seq_runs), gpu_only_(gpu_only) {
  }

  void run(const Weights& weights, const Plan& plan) {
    const Config& config = weights.config();
    const std::vector<Token> tokens = bench::sample_tokens(config.context, config.vocab_size, 7);
    // Los motores de CPU van de a uno: cada uno guarda una copia traspuesta de
    // los pesos, que en el modelo mas grande son 618 MB.
    std::vector<Row> prefill;
    std::vector<Row> decode;
    std::vector<std::vector<float>> prefill_logits(plan.prompts.size());
    std::vector<std::vector<float>> decode_logits(plan.contexts.size());
    for (const int length : plan.prompts) {
      prefill.emplace_back(
          "prefill", describe(config) + " tokens=" + std::to_string(length), length);
    }
    for (const int context : plan.contexts) {
      decode.emplace_back("decode", describe(config) + " context=" + std::to_string(context), 1);
    }
    for (const int threads : thread_counts()) {
      const engine::CpuEngine cpu(weights, engine::LinearKernel::Fast, threads);
      const std::string variant = threads == 1 ? "cpu_opt" : "cpu_mt";
      const std::string suffix = threads == 1 ? "" : " threads=" + std::to_string(threads);
      // Con un hilo, un prefill largo tarda cerca de un minuto por corrida.
      for (std::size_t i = 0; i < plan.prompts.size() && threads > 1; ++i) {
        engine::Cache cache = cpu.new_cache();
        time_cpu(prefill[i], "prefill_" + variant, suffix, [&] {
          bench::reset(cache);
          prefill_logits[i] = cpu.prefill(tokens.data(), plan.prompts[i], cache);
        });
      }
      for (std::size_t i = 0; i < plan.contexts.size(); ++i) {
        bench::DecodeStep step(cpu, tokens, plan.contexts[i]);
        time_cpu(decode[i], "decode_" + variant, suffix, [&] {
          decode_logits[i] = step.run();
        });
      }
    }
    if (seq_runs_ > 0 && plan.naive && !gpu_only_) {
      measure_reference(weights, tokens, plan);
    }

    const std::pair<const char*, GpuKernels> versions[] = {{"gpu_naive", GpuKernels::naive()},
                                                           {"gpu_opt", {}}};
    for (const auto& [variant, kernels] : versions) {
      const bool optimized = std::string(variant) == "gpu_opt";
      if (!optimized && !plan.naive) {
        continue;
      }
      engine::GpuEngine gpu(weights, kernels);
      engine::GpuCache cache = gpu.new_cache();
      for (std::size_t i = 0; i < plan.prompts.size(); ++i) {
        std::vector<float> logits;
        const bench::Stats stats = bench::measure_gpu(options_, [&] {
          cache.rewind(0);
          logits = gpu.prefill(tokens.data(), plan.prompts[i], cache);
        });
        check(prefill[i], variant, logits, prefill_logits[i]);
        report_.add("prefill_" + std::string(variant), prefill[i].params, stats);
        (optimized ? prefill[i].gpu_us : prefill[i].naive_us) = stats.median_us;
      }
      for (std::size_t i = 0; i < plan.contexts.size(); ++i) {
        const int context = plan.contexts[i];
        cache.rewind(0);
        gpu.prefill(tokens.data(), context, cache);
        // Se compara el primer paso: volver atras no deshace el historial de la
        // convolucion, asi que los demas tardan lo mismo pero dan otros logits.
        const Token next = tokens[static_cast<std::size_t>(context)];
        check(decode[i], variant, gpu.decode_step(next, cache), decode_logits[i]);
        const bench::Stats stats = bench::measure_gpu(options_, [&] {
          cache.rewind(context);
          gpu.decode_step(next, cache);
        });
        report_.add("decode_" + std::string(variant), decode[i].params, stats);
        (optimized ? decode[i].gpu_us : decode[i].naive_us) = stats.median_us;
      }
      if (optimized && !plan.batches.empty()) {
        measure_batches(gpu, tokens, plan);
      }
    }
    rows_.insert(rows_.end(), prefill.begin(), prefill.end());
    rows_.insert(rows_.end(), decode.begin(), decode.end());
  }

  void print() const {
    std::printf(
        "\nmedianas en milisegundos; la CPU, con la cantidad de hilos que mejor anduvo\n"
        "%-8s %-46s %10s %-8s %11s %9s %9s %11s\n",
        "",
        "",
        "CPU",
        "",
        "GPU naive",
        "GPU",
        "CPU/GPU",
        "us/token");
    for (const Row& row : rows_) {
      char naive[32] = "-";
      if (row.naive_us > 0.0) {
        std::snprintf(naive, sizeof naive, "%.2f", row.naive_us / 1e3);
      }
      std::printf("%-8s %-46s %10.2f %-8s %11s %9.3f %9.2f %11.1f\n",
                  row.what.c_str(),
                  row.params.c_str(),
                  row.cpu_us / 1e3,
                  row.cpu.c_str(),
                  naive,
                  row.gpu_us / 1e3,
                  row.cpu_us / row.gpu_us,
                  row.gpu_us / row.tokens);
    }
    if (!batches_.empty()) {
      std::printf("\nvarias secuencias en un paso, eligiendo el token con top-p\n%s",
                  batches_.c_str());
    }
    std::printf("\nmayor diferencia con los logits de la CPU: %.3g, sobre valores de hasta %.3g\n",
                accuracy_.error,
                accuracy_.largest);
  }

 private:
  // Un hilo, los nucleos y todos los hilos: en las capas lineales dos hilos por
  // nucleo restan, y en la atencion suman (entrada 10 de la bitacora).
  std::vector<int> thread_counts() const {
    const int all = static_cast<int>(std::max(2u, std::thread::hardware_concurrency()));
    if (gpu_only_) {
      return {all};
    }
    if (options_.quick || all < 4) {
      return {1, 2};
    }
    return {1, all / 2, all};
  }

  template <class Operation>
  void time_cpu(Row& row,
                const std::string& variant,
                const std::string& suffix,
                Operation&& operation) {
    if (gpu_only_) {
      operation();
      return;
    }
    const bench::Stats stats = bench::measure_cpu(options_, operation);
    report_.add(variant, row.params + suffix, stats);
    if (row.cpu_us == 0.0 || stats.median_us < row.cpu_us) {
      row.cpu_us = stats.median_us;
      row.cpu = suffix.empty() ? "1 hilo" : suffix.substr(suffix.find('=') + 1) + " hilos";
    }
  }

  void check(const Row& row,
             const std::string& variant,
             const std::vector<float>& logits,
             const std::vector<float>& expected) {
    bench::check(variant + " " + row.what + " " + row.params,
                 logits.data(),
                 expected.data(),
                 expected.size(),
                 false,
                 accuracy_);
  }

  // La forma directa en un hilo, sin calentamiento y con pocas corridas: el
  // prefill de 2048 tokens tarda minutos.
  void measure_reference(const Weights& weights,
                         const std::vector<Token>& tokens,
                         const Plan& plan) {
    bench::Options few = options_;
    few.runs = seq_runs_;
    few.warmup = 0;
    few.min_batch_us = 0.0;
    const engine::CpuEngine reference(weights);
    for (const int length : plan.prompts) {
      engine::Cache cache = reference.new_cache();
      const bench::Stats stats = bench::measure(few, [&, first = true](long) mutable {
        // El arnes descarta la primera llamada: aqui costaria minutos.
        if (std::exchange(first, false)) {
          return 0.0;
        }
        const auto start = std::chrono::steady_clock::now();
        bench::reset(cache);
        reference.prefill(tokens.data(), length, cache);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        return std::chrono::duration<double, std::micro>(elapsed).count();
      });
      report_.add("prefill_cpu_seq",
                  describe(weights.config()) + " tokens=" + std::to_string(length),
                  stats);
    }
  }

  void measure_batches(engine::GpuEngine& gpu, const std::vector<Token>& tokens, const Plan& plan) {
    const Config& config = gpu.config();
    const int context = plan.contexts.back();
    const Token next = tokens[static_cast<std::size_t>(context)];
    std::vector<engine::GpuCache> caches;
    double one_us = 0.0;
    for (const int batch : plan.batches) {
      while (static_cast<int>(caches.size()) < batch) {
        caches.push_back(gpu.new_cache());
        gpu.prefill(tokens.data(), context, caches.back());
      }
      std::vector<engine::BatchEntry> entries;
      for (int i = 0; i < batch; ++i) {
        entries.push_back({&caches[static_cast<std::size_t>(i)], next, {1.f, 0, 0.9f}, 0.5f});
      }
      const bench::Stats stats = bench::measure_gpu(options_, [&] {
        for (int i = 0; i < batch; ++i) {
          caches[static_cast<std::size_t>(i)].rewind(context);
        }
        gpu.decode_batch(entries);
      });
      report_.add("decode_gpu_batch",
                  describe(config) + " context=" + std::to_string(context) +
                      " batch=" + std::to_string(batch),
                  stats);
      if (one_us == 0.0) {
        one_us = stats.median_us;
      }
      char line[200];
      std::snprintf(line,
                    sizeof line,
                    "  %2d secuencias: %8.3f ms por paso, %7.0f tokens/s, %.2f veces una, "
                    "%.0f MB de KV caches\n",
                    batch,
                    stats.median_us / 1e3,
                    1e6 * batch / stats.median_us,
                    batch * one_us / stats.median_us,
                    static_cast<double>(engine::GpuCache::bytes(config)) * batch / 1e6);
      batches_ += line;
    }
  }

  const bench::Options& options_;
  bench::Report& report_;
  const int seq_runs_;
  const bool gpu_only_;
  bench::Accuracy accuracy_;
  std::vector<Row> rows_;
  std::string batches_;
};

Config scale_config(int d_model, int layers, int context) {
  Config config;
  config.vocab_size = 1024;
  config.d_model = d_model;
  config.n_layers = layers;
  config.n_heads = std::max(1, d_model / 64);
  config.context = context;
  config.conv_width = 4;
  return config;
}

}

int main(int argc, char** argv) {
  std::string model;
  std::string seq_runs = "0";
  std::string gpu_only = "no";
  const bench::Options options = bench::parse_options(
      argc,
      argv,
      {{"--model",
        "CARPETA",
        "el modelo principal; por defecto, uno de 1024 x 12 sin entrenar",
        &model},
       {"--seq-runs", "N", "corridas de cpu_seq en el prefill, que tarda minutos (0)", &seq_runs},
       {"--gpu-only", "si|no", "no mide la CPU, solo compara con sus logits (no)", &gpu_only}});

  bench::Report report("scale",
                       "cuanto tardan los modelos grandes en la GPU y en la CPU",
                       options,
                       bench::gpu_environment());
  ScaleBench bench(options, report, std::atoi(seq_runs.c_str()), gpu_only == "si");
  if (options.quick) {
    const Weights weights = engine::untrained_weights(scale_config(32, 1, 16), 1);
    bench.run(weights, {{8}, {12}, {1}, true});
    bench.run(weights.with_window(4), {{8}, {}, {}, false});
  } else {
    const Weights weights = model.empty()
                                ? engine::untrained_weights(scale_config(1024, 12, 2048), 1)
                                : Weights::load(model + "/weights.bin");
    const int last = weights.config().context - 1;
    bench.run(weights, {{32, 128, 512, last + 1}, {32, 128, 512, last}, {1, 4, 16}, true});
    for (const int window : {128, 512}) {
      bench.run(weights.with_window(window), {{last + 1}, {last}, {}, false});
    }
    const std::pair<int, int> sizes[] = {{512, 6}, {512, 12}, {768, 6}, {768, 12}, {1024, 6}};
    for (const auto& [d_model, layers] : sizes) {
      bench.run(engine::untrained_weights(scale_config(d_model, layers, 2048), 1),
                {{2048}, {2047}, {}, false});
    }
  }
  bench.print();
  if (options.quick) {
    std::printf("aviso: --quick usa un modelo minimo\n");
  }
  if (!BY_BACKEND(true, false)) {
    std::printf("aviso: la GPU es la emulacion en CPU; sus tiempos no dicen nada de una GPU\n");
  }
  return 0;
}
