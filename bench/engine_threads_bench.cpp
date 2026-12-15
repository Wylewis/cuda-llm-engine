// Cuanto gana el motor entero con varios hilos: el prefill segun el largo del
// prompt, un paso de decode segun el contexto, y un paso de decode en modelos
// con mas o menos capas, que es lo que dice si manda el calculo o la memoria.
// Cada caso se mide de dos maneras: repartiendo una operacion solo cuando a
// cada hilo le toca bastante trabajo, que es como corre el motor, y
// repartiendo siempre (las variantes que terminan en _split_always).

#include <cstddef>
#include <cstdio>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "bench/engine_model.h"
#include "bench/harness.h"
#include "src/engine/cpu_engine.h"
#include "src/engine/weights.h"

namespace {

struct Mode {
  const char* suffix;
  engine::Split split;
};

const Mode MODES[] = {
    {"", engine::Split::WhenWorthIt},
    {"_split_always", engine::Split::Always},
};

// Mediana por (variante, tamano, hilos).
using Medians = std::map<std::tuple<std::string, int, int>, double>;

void print_scaling(const char* title,
                   const char* size_name,
                   const std::string& variant,
                   const std::vector<int>& sizes,
                   const std::vector<int>& thread_counts,
                   const Medians& medians) {
  std::printf("\n%s: veces mas rapido que con un hilo\n%10s %12s", title, size_name, "1 hilo, ms");
  for (const int threads : thread_counts) {
    if (threads > 1) {
      std::printf(" %8d", threads);
    }
  }
  std::printf("\n");
  for (const int size : sizes) {
    const double one = medians.at({variant, size, 1});
    std::printf("%10d %12.3f", size, one / 1e3);
    for (const int threads : thread_counts) {
      if (threads > 1) {
        std::printf(" %8.2f", one / medians.at({variant, size, threads}));
      }
    }
    std::printf("\n");
  }
}

}

int main(int argc, char** argv) {
  std::string model = "models/tinystories";
  const bench::Options options = bench::parse_options(
      argc, argv, {{"--model", "CARPETA", "modelo que se mide (models/tinystories)", &model}});
  const engine::Weights weights = bench::load_model(options, model);
  const engine::Config& config = weights.config();
  const engine::CpuEngine reference(weights);
  const std::vector<int> thread_counts = bench::thread_counts(options);

  std::vector<int> lengths;
  for (const int length : {1, 8, 32, 64, 128, 256, 512, 1024, 2048}) {
    if (length <= config.context) {
      lengths.push_back(length);
    }
  }
  // El ultimo contexto deja lugar para un token mas, el que se genera.
  std::vector<int> contexts;
  for (const int context : {1, 8, 32, 64, 128, 256, 512, 1024, 2048}) {
    if (context < config.context) {
      contexts.push_back(context);
    }
  }
  contexts.push_back(config.context - 1);
  const std::vector<int> layer_counts =
      options.quick ? std::vector<int>{1, 2} : std::vector<int>{1, 2, 4, 6, 8, 12, 16};
  const int layers_context = options.quick ? 4 : 8;
  const std::vector<engine::Token> tokens =
      bench::sample_tokens(config.context, config.vocab_size, 7);

  bench::Report report("engine_threads",
                       "cuanto gana el motor entero con varios hilos, en prefill y en decode",
                       options,
                       bench::host_environment());
  bench::describe_model(config);

  Medians medians;

  for (const int length : lengths) {
    // Los logits del forward completo en un hilo: lo que tiene que dar cada caso.
    const std::vector<float> full = reference.forward(tokens.data(), length);
    const std::vector<float> expected(full.end() - config.vocab_size, full.end());
    for (const Mode& mode : MODES) {
      const std::string variant = std::string("prefill") + mode.suffix;
      for (const int threads : thread_counts) {
        const engine::CpuEngine engine(weights, engine::LinearKernel::Fast, threads, mode.split);
        engine::Cache cache = engine.new_cache();
        std::vector<float> logits;
        const bench::Stats stats = bench::measure_cpu(options, [&] {
          bench::reset(cache);
          logits = engine.prefill(tokens.data(), length, cache);
        });
        if (logits != expected) {
          std::fprintf(stderr,
                       "%s tokens=%d threads=%d: no da los logits de un hilo\n",
                       variant.c_str(),
                       length,
                       threads);
          return 1;
        }
        report.add(variant,
                   "tokens=" + std::to_string(length) + " threads=" + std::to_string(threads),
                   stats);
        medians[{variant, length, threads}] = stats.median_us;
      }
    }
  }

  for (const int context : contexts) {
    const std::vector<float> full = reference.forward(tokens.data(), context + 1);
    const std::vector<float> expected(full.end() - config.vocab_size, full.end());
    for (const Mode& mode : MODES) {
      const std::string variant = std::string("decode") + mode.suffix;
      for (const int threads : thread_counts) {
        const engine::CpuEngine engine(weights, engine::LinearKernel::Fast, threads, mode.split);
        bench::DecodeStep step(engine, tokens, context);
        std::vector<float> logits;
        const bench::Stats stats = bench::measure_cpu(options, [&] {
          logits = step.run();
        });
        if (logits != expected) {
          std::fprintf(stderr,
                       "%s context=%d threads=%d: no da los logits de un hilo\n",
                       variant.c_str(),
                       context,
                       threads);
          return 1;
        }
        report.add(variant,
                   "context=" + std::to_string(context) + " threads=" + std::to_string(threads),
                   stats);
        medians[{variant, context, threads}] = stats.median_us;
      }
    }
  }

  // Modelos iguales al medido salvo en la cantidad de capas, con pesos al azar.
  engine::Config layers_config = config;
  for (const int layers : layer_counts) {
    layers_config.n_layers = layers;
    const engine::Weights random = engine::random_weights(layers_config, 2026);
    const engine::CpuEngine random_reference(random);
    const std::vector<float> full = random_reference.forward(tokens.data(), layers_context + 1);
    const std::vector<float> expected(full.end() - config.vocab_size, full.end());
    for (const Mode& mode : MODES) {
      const std::string variant = std::string("decode_layers") + mode.suffix;
      for (const int threads : thread_counts) {
        const engine::CpuEngine engine(random, engine::LinearKernel::Fast, threads, mode.split);
        bench::DecodeStep step(engine, tokens, layers_context);
        std::vector<float> logits;
        const bench::Stats stats = bench::measure_cpu(options, [&] {
          logits = step.run();
        });
        if (logits != expected) {
          std::fprintf(stderr,
                       "%s layers=%d threads=%d: no da los logits de un hilo\n",
                       variant.c_str(),
                       layers,
                       threads);
          return 1;
        }
        report.add(variant,
                   "layers=" + std::to_string(layers) + " threads=" + std::to_string(threads),
                   stats);
        medians[{variant, layers, threads}] = stats.median_us;
      }
    }
  }

  print_scaling("prefill", "tokens", "prefill", lengths, thread_counts, medians);
  print_scaling("prefill, repartiendo siempre",
                "tokens",
                "prefill_split_always",
                lengths,
                thread_counts,
                medians);
  print_scaling("paso de decode", "contexto", "decode", contexts, thread_counts, medians);
  print_scaling("paso de decode, repartiendo siempre",
                "contexto",
                "decode_split_always",
                contexts,
                thread_counts,
                medians);
  print_scaling("paso de decode segun las capas, repartiendo siempre",
                "capas",
                "decode_layers_split_always",
                layer_counts,
                thread_counts,
                medians);
  std::printf("el paso segun las capas se mide con %d tokens de contexto y pesos al azar\n",
              layers_context);
  if (options.quick) {
    std::printf("aviso: --quick usa un modelo minimo con pesos al azar, no el entrenado\n");
  }
  return 0;
}
