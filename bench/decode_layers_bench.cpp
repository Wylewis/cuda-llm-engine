// Cuanto cuesta cada capa de un paso de decode segun cuantas capas tiene el
// modelo. Los modelos son iguales al entrenado salvo en la cantidad de capas,
// con pesos al azar. Si el costo por capa sube cuando los pesos dejan de
// entrar en la cache, el decode no esta limitado solo por el calculo.

#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

#include "bench/engine_model.h"
#include "bench/harness.h"
#include "src/engine/cpu_engine.h"
#include "src/engine/cpu_kernels.h"
#include "src/engine/weights.h"

namespace {

struct Row {
  std::string variant;
  int layers;
  double megabytes;
  double step_us;
  double per_layer_us;
};

// Los tiempos de `stats` menos una parte fija, repartidos entre `layers`.
bench::Stats per_layer(const bench::Stats& stats, double fixed_us, int layers) {
  bench::Stats result = stats;
  result.min_us = (stats.min_us - fixed_us) / layers;
  result.q1_us = (stats.q1_us - fixed_us) / layers;
  result.median_us = (stats.median_us - fixed_us) / layers;
  result.q3_us = (stats.q3_us - fixed_us) / layers;
  result.max_us = (stats.max_us - fixed_us) / layers;
  return result;
}

}

int main(int argc, char** argv) {
  std::string model = "models/tinystories";
  const bench::Options options = bench::parse_options(
      argc,
      argv,
      {{"--model", "CARPETA", "modelo cuya forma se usa (models/tinystories)", &model}});
  // Del modelo solo se toma la configuracion: los pesos de cada caso son al azar.
  engine::Config config = bench::load_model(options, model).config();
  const int context = options.quick ? 4 : 8;
  const std::vector<int> layer_counts =
      options.quick ? std::vector<int>{1, 2} : std::vector<int>{1, 2, 4, 6, 8, 12, 16};

  bench::Report report("decode_layers",
                       "cuanto cuesta cada capa de un paso de decode segun las capas del modelo",
                       options,
                       bench::host_environment());

  std::vector<Row> rows;
  for (const int layers : layer_counts) {
    config.n_layers = layers;
    const engine::Weights weights = engine::random_weights(config, 2026);
    const std::vector<engine::Token> tokens =
        bench::sample_tokens(config.context, config.vocab_size, 7);
    const std::string params = "layers=" + std::to_string(layers);
    const int d = config.d_model;
    const int vocab = config.vocab_size;
    std::vector<float> tok_emb_t(static_cast<std::size_t>(vocab) * d);
    engine::cpu::transpose(weights.tok_emb(), tok_emb_t.data(), vocab, d);

    for (const bench::EngineKind& kind : bench::ENGINE_KINDS) {
      const std::string variant = kind.variant;
      const bool fast = kind.linear == engine::LinearKernel::Fast;
      const engine::CpuEngine engine(weights, kind.linear);
      bench::DecodeStep step(engine, tokens, context);
      const bench::Stats whole = bench::measure_cpu(options, [&] {
        step.run();
      });

      // Lo que un paso hace fuera de las capas: el embedding, el LayerNorm
      // final y los logits. Se mide aparte para restarlo.
      std::vector<float> x(static_cast<std::size_t>(d));
      std::vector<float> normed(static_cast<std::size_t>(d));
      std::vector<float> logits(static_cast<std::size_t>(vocab));
      const bench::Stats fixed = bench::measure_cpu(options, [&] {
        engine::cpu::embed(
            tokens.data(), context, weights.tok_emb(), weights.pos_emb(), x.data(), 1, d);
        engine::cpu::layer_norm(
            x.data(), weights.ln_f_weight(), weights.ln_f_bias(), normed.data(), 1, d);
        if (fast) {
          engine::cpu::linear_axpy_blocked(
              normed.data(), tok_emb_t.data(), nullptr, logits.data(), 1, d, vocab);
        } else {
          engine::cpu::linear(
              normed.data(), weights.tok_emb(), nullptr, logits.data(), 1, d, vocab);
        }
      });

      report.add(variant, params, whole);
      report.add(variant + "_outside_layers", params, fixed);
      const bench::Stats layer = per_layer(whole, fixed.median_us, layers);
      report.add(variant + "_per_layer", params, layer);
      rows.push_back(
          {variant,
           layers,
           static_cast<double>(engine::Weights::parameter_count(config)) * sizeof(float) / 1e6,
           whole.median_us,
           layer.median_us});
    }
  }

  std::printf("\nmedianas, con %d tokens de contexto\n%-10s %8s %12s %14s %14s\n",
              context,
              "version",
              "capas",
              "pesos, MB",
              "ms por paso",
              "ms por capa");
  for (const Row& row : rows) {
    std::printf("%-10s %8d %12.1f %14.3f %14.4f\n",
                row.variant.c_str(),
                row.layers,
                row.megabytes,
                row.step_us / 1e3,
                row.per_layer_us / 1e3);
  }
  std::printf("ms por capa: el paso menos lo que se hace fuera de las capas, entre las capas\n");
  if (options.quick) {
    std::printf("aviso: --quick usa un modelo minimo, no la forma del entrenado\n");
  }
  return 0;
}
