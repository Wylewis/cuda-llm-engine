// Los datos del roofline: los dos techos de la tarjeta, cuantos bytes lee y
// cuantas operaciones hace por segundo, y las pasadas del motor en que
// bench/roofline.py busca cuanto tarda cada kernel.
//
//   ./bench/nsys_profile.sh CAPTURA build-cuda/roofline_bench --model models/tinystories

#include <chrono>
#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

#include "cuda_compat.h"
#include "bench/engine_model.h"
#include "bench/gpu_clock.h"
#include "bench/harness.h"
#include "src/engine/gpu_buffer.h"
#include "src/engine/gpu_engine.h"
#include "src/engine/range.h"
#include "src/engine/weights.h"

namespace {

using engine::Token;
using engine::gpu::Buffer;

constexpr int THREADS = 256;
constexpr int CHAINS = 8;
constexpr int UNROLLED = 16;

// Suma un arreglo entre todos los hilos. Cada uno salta de a `stride`, que es
// cuantos hilos hay, y asi los de un warp leen valores seguidos.
__global__ void read_kernel(const float* x, std::size_t count, std::size_t stride, float* out) {
  float sum = 0.f;
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
    sum += x[i];
  }
  // Nunca pasa, pero el compilador no lo sabe: sin esto borraria las lecturas.
  if (sum == -1.f) {
    *out = sum;
  }
}

// Multiplicaciones con suma y casi nada mas. Las CHAINS cadenas son
// independientes, para no esperar el resultado de una instruccion antes de lanzar
// la proxima. Cada vuelta hace UNROLLED pasos: con uno solo, sumar y comparar el
// contador del lazo se llevaba una quinta parte del tiempo.
__global__ void multiply_add_kernel(float a, float b, int steps, float* out) {
  float chain[CHAINS];
  for (int c = 0; c < CHAINS; ++c) {
    chain[c] = static_cast<float>(threadIdx.x + c);
  }
  for (int i = 0; i < steps; i += UNROLLED) {
    for (int step = 0; step < UNROLLED; ++step) {
      for (int c = 0; c < CHAINS; ++c) {
        chain[c] = chain[c] * a + b;
      }
    }
  }
  float sum = 0.f;
  for (int c = 0; c < CHAINS; ++c) {
    sum += chain[c];
  }
  if (sum == -1.f) {
    *out = sum;
  }
}

void measure_ceilings(const bench::Options& options, bench::Report& report) {
  // 256 MB, para que nada quede en la cache de la tarjeta, que tiene 4.
  const std::size_t count = options.quick ? 1u << 12 : 1u << 26;
  const unsigned blocks = options.quick ? 2 : 4096;
  const int steps = options.quick ? UNROLLED : 1024;
  const std::vector<float> zeros(count, 0.f);
  const Buffer<float> x(zeros.data(), count);
  const Buffer<float> out(1);
  const std::size_t threads = static_cast<std::size_t>(blocks) * THREADS;
  report.add("memory_read",
             "bytes=" + std::to_string(count * sizeof(float)),
             bench::measure_gpu(options, [&] {
               launch(
                   read_kernel, dim3(blocks), dim3(THREADS), x.data(), count, threads, out.data());
             }));
  // Cada paso de cada cadena son dos operaciones.
  report.add(
      "multiply_add",
      "flops=" + std::to_string(2 * threads * CHAINS * static_cast<std::size_t>(steps)),
      bench::measure_gpu(options, [&] {
        launch(multiply_add_kernel, dim3(blocks), dim3(THREADS), 0.999f, 0.001f, steps, out.data());
      }));
}

class Passes {
 public:
  Passes(const bench::Options& options, bench::Report& report, const engine::Weights& weights)
      : options_(options),
        report_(report),
        config_(weights.config()),
        tokens_(bench::sample_tokens(config_.context, config_.vocab_size, 7)),
        engine_(weights) {
  }

  // El prompt entero, hasta el primer token.
  void prefill() {
    engine::GpuCache cache = engine_.new_cache();
    run("phase=prefill rows=" + std::to_string(config_.context), [&] {
      cache.rewind(0);
      engine_.prefill_and_choose(tokens_.data(), config_.context, cache, SAMPLING, 0.5f);
    });
  }

  // Un token mas para cada secuencia, con el contexto lleno salvo ese lugar.
  void decode(int batch) {
    std::vector<engine::GpuCache> caches;
    std::vector<engine::BatchEntry> entries;
    caches.reserve(static_cast<std::size_t>(batch));
    for (int i = 0; i < batch; ++i) {
      caches.push_back(engine_.new_cache());
      engine_.prefill(tokens_.data(), config_.context - 1, caches.back());
      entries.push_back({&caches.back(), tokens_.back(), SAMPLING, 0.5f});
    }
    run("phase=decode rows=" + std::to_string(batch), [&] {
      for (engine::GpuCache& cache : caches) {
        cache.rewind(config_.context - 1);
      }
      engine_.decode_batch(entries);
    });
  }

 private:
  static constexpr engine::Sampling SAMPLING = {1.f, 0, 0.9f};

  // Cada pasada va en un rango con sus parametros, que bench/roofline.py lee.
  template <class Pass>
  void run(const std::string& phase, Pass&& pass) {
    const std::string params = "d_model=" + std::to_string(config_.d_model) +
                               " layers=" + std::to_string(config_.n_layers) +
                               " context=" + std::to_string(config_.context) +
                               " conv_width=" + std::to_string(config_.conv_width) +
                               " vocab=" + std::to_string(config_.vocab_size) + " " + phase;
#ifdef __CUDACC__
    bench::cool_gpu(options_);
#endif
    bench::ramp_gpu(options_, pass);
    std::vector<double> samples;
    for (int i = 0; i < options_.runs; ++i) {
      const engine::Range range(params.c_str());
      const auto start = std::chrono::steady_clock::now();
      pass();
      samples.push_back(
          std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
              .count());
    }
    report_.add("pass", params, bench::summarize(samples, 1));
  }

  const bench::Options& options_;
  bench::Report& report_;
  const engine::Config config_;
  const std::vector<Token> tokens_;
  engine::GpuEngine engine_;
};

}

int main(int argc, char** argv) {
  std::string model = "models/tinystories";
  const bench::Options options = bench::parse_options(
      argc, argv, {{"--model", "CARPETA", "modelo que se mide (models/tinystories)", &model}});
  const engine::Weights weights = bench::load_model(options, model);
  bench::Report report("roofline",
                       "cuanto puede leer y calcular la tarjeta, y cuanto logra cada kernel",
                       options,
                       bench::gpu_environment());
  measure_ceilings(options, report);
  Passes passes(options, report, weights);
  passes.prefill();
  passes.decode(1);
  passes.decode(options.quick ? 2 : 16);
  if (!BY_BACKEND(true, false)) {
    std::printf("aviso: la GPU es la emulacion en CPU; sus tiempos no dicen nada de una GPU\n");
  }
  return 0;
}
