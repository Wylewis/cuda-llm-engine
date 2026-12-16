// Cuanto cuesta elegir el proximo token, en la CPU y en la GPU, segun cuantas
// filas de logits haya. Los logits son los del modelo, que reparte la
// probabilidad de forma muy desigual. Como el motor los deja en la GPU, lo que
// se compara es el camino entero: bajar los logits y elegir en la CPU, o elegir
// en la GPU y bajar los tokens.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "cuda_compat.h"
#include "bench/engine_model.h"
#include "bench/gpu_clock.h"
#include "bench/harness.h"
#include "src/engine/cpu_engine.h"
#include "src/engine/gpu_buffer.h"
#include "src/engine/gpu_sampling.h"
#include "src/engine/sampling.h"
#include "src/engine/weights.h"

namespace {

using engine::Sampling;
using engine::Token;
using engine::gpu::Buffer;
using engine::gpu::SampleRow;

struct Mode {
  const char* name;
  Sampling sampling;
};

const Mode MODES[] = {{"greedy", {0.f, 0, 1.f}},
                      {"temperature", {1.f, 0, 1.f}},
                      {"top_k", {1.f, 40, 1.f}},
                      {"top_p", {1.f, 0, 0.9f}}};

}

int main(int argc, char** argv) {
  std::string model = "models/tinystories";
  const bench::Options options = bench::parse_options(
      argc, argv, {{"--model", "CARPETA", "modelo que se mide (models/tinystories)", &model}});
  const engine::Weights weights = bench::load_model(options, model);
  const engine::Config& config = weights.config();
  const int vocab = config.vocab_size;
  const int max_rows = options.quick ? 4 : 64;
  const std::vector<int> row_counts =
      options.quick ? std::vector<int>{1, 4} : std::vector<int>{1, 4, 16, 64};

  // Una fila por posicion de un texto que escribe el propio modelo: los logits
  // de texto de verdad son mas desparejos que los de tokens cualesquiera.
  const engine::CpuEngine engine(weights, engine::LinearKernel::Fast);
  std::vector<Token> text = {0};
  const std::vector<Token> written = engine.generate_greedy(text.data(), 1, max_rows - 1);
  text.insert(text.end(), written.begin(), written.end());
  text.resize(static_cast<std::size_t>(max_rows));
  const std::vector<float> logits = engine.forward(text.data(), max_rows);
  const Buffer<float> device_logits(logits.data(), logits.size());

  bench::Report report("gpu_sampling",
                       "cuanto cuesta elegir el proximo token en la CPU y en la GPU",
                       options,
                       bench::gpu_environment());
  std::map<std::tuple<std::string, std::string, int>, double> medians;
  for (const Mode& mode : MODES) {
    for (const int rows : row_counts) {
      const std::size_t count = static_cast<std::size_t>(rows);
      const std::string params = std::string("mode=") + mode.name + " rows=" + std::to_string(rows);
      const auto record = [&](const std::string& variant, const bench::Stats& stats) {
        report.add(variant, params, stats);
        medians[{variant, mode.name, rows}] = stats.median_us;
      };
      std::vector<SampleRow> with;
      for (int r = 0; r < rows; ++r) {
        with.push_back({mode.sampling, engine::uniform(11, static_cast<std::uint64_t>(r))});
      }
      std::vector<Token> tokens(count);
      const auto choose = [&](const float* from, auto&& function) {
        for (int r = 0; r < rows; ++r) {
          const std::size_t row = static_cast<std::size_t>(r);
          tokens[row] = function(from + row * vocab, vocab, mode.sampling, with[row].u);
        }
      };
      record("cpu_sorted", bench::measure_cpu(options, [&] {
               choose(logits.data(), engine::sample_sorted);
             }));
      const std::vector<Token> expected = tokens;
      record("cpu_heap", bench::measure_cpu(options, [&] {
               choose(logits.data(), engine::sample);
             }));
      if (tokens != expected) {
        std::fprintf(stderr, "cpu_heap %s: elige otros tokens\n", params.c_str());
        return 1;
      }
      // Los logits bajan y elige la CPU.
      std::vector<float> host_logits(count * static_cast<std::size_t>(vocab));
      record("cpu_heap_e2e", bench::measure_gpu(options, [&] {
               device_logits.download(host_logits.data(), host_logits.size());
               choose(host_logits.data(), engine::sample);
             }));
      // Elige la GPU: suben los parametros y bajan los tokens.
      Buffer<SampleRow> device_with(with.data(), count);
      const Buffer<Token> device_tokens(count);
      const auto kernel = [&] {
        engine::gpu::sample(
            device_logits.data(), device_with.data(), device_tokens.data(), rows, vocab);
      };
      record("gpu", bench::measure_gpu(options, kernel));
      record("gpu_e2e", bench::measure_gpu(options, [&] {
               device_with.upload(with.data(), count);
               kernel();
               device_tokens.download(tokens.data(), count);
             }));
      if (tokens != expected) {
        std::fprintf(stderr, "gpu %s: elige otros tokens\n", params.c_str());
        return 1;
      }
    }
  }

  std::printf("\nmedianas en microsegundos\n%-12s %6s %12s %12s %14s %10s %10s\n",
              "modo",
              "filas",
              "cpu_sorted",
              "cpu_heap",
              "bajar + heap",
              "gpu",
              "gpu entero");
  for (const Mode& mode : MODES) {
    for (const int rows : row_counts) {
      std::printf("%-12s %6d", mode.name, rows);
      for (const char* variant : {"cpu_sorted", "cpu_heap", "cpu_heap_e2e", "gpu", "gpu_e2e"}) {
        std::printf(" %11.2f", medians.at({variant, mode.name, rows}));
      }
      std::printf("\n");
    }
  }
  if (!BY_BACKEND(true, false)) {
    std::printf("aviso: esto es la emulacion en CPU; sus tiempos no dicen nada de una GPU\n");
  }
  return 0;
}
