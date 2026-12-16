// Cuanto tarda la atencion en la GPU, en su primera version, segun el largo de
// la secuencia, completa y con ventana. Son tres kernels que se pasan por la
// memoria global la matriz de puntajes entera; se miden juntos y por separado.
// La CPU, en un hilo y repartida entre varios.
//
// Dos formas. La del modelo entrenado, con las consultas, claves y valores de
// su primera capa. Y la de los modelos grandes del enunciado, d_model 1024 con
// 16 cabezas, con valores al azar: la atencion sola no necesita sus pesos.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "cuda_compat.h"
#include "bench/engine_model.h"
#include "bench/gpu_accuracy.h"
#include "bench/gpu_clock.h"
#include "bench/harness.h"
#include "src/engine/cpu_kernels.h"
#include "src/engine/cpu_mt_kernels.h"
#include "src/engine/gpu_buffer.h"
#include "src/engine/gpu_kernels.h"
#include "src/engine/gpu_opt_kernels.h"

#include "src/engine/thread_pool.h"
#include "src/engine/weights.h"

namespace {

namespace cpu = engine::cpu;
namespace cpu_mt = engine::cpu_mt;
namespace gpu = engine::gpu;
using gpu::Buffer;

// Una secuencia de `capacity` posiciones, de la que cada medicion usa las
// primeras.
struct Shape {
  int n_heads;
  int head_dim;
  int capacity;
  std::vector<float> qkv;  // [capacity x 3 d_model]
  std::vector<int> lengths;
  std::vector<int> windows;

  int d_model() const {
    return n_heads * head_dim;
  }
};

// Las consultas, claves y valores de la primera capa del modelo.
Shape trained_shape(const engine::Weights& weights, bool quick) {
  const engine::Config& config = weights.config();
  const engine::LayerWeights& layer = weights.layer(0);
  const int d = config.d_model;
  const std::size_t cells = static_cast<std::size_t>(config.context) * d;
  const std::vector<engine::Token> tokens =
      bench::sample_tokens(config.context, config.vocab_size, 7);
  std::vector<float> x(cells);
  std::vector<float> normed(cells);
  Shape shape{config.n_heads, config.head_dim(), config.context, {}, {}, {0}};
  shape.qkv.resize(3 * cells);
  cpu::embed(tokens.data(), 0, weights.tok_emb(), weights.pos_emb(), x.data(), config.context, d);
  cpu::layer_norm(x.data(), layer.ln2_weight, layer.ln2_bias, normed.data(), config.context, d);
  cpu::linear(
      normed.data(), layer.qkv_weight, layer.qkv_bias, shape.qkv.data(), config.context, d, 3 * d);
  for (int length = 1; length < config.context; length *= 4) {
    shape.lengths.push_back(length);
  }
  shape.lengths.push_back(config.context);
  if (quick) {
    shape.lengths = {1, 8};
  }
  return shape;
}

Shape scaling_shape(bool quick) {
  Shape shape{16, 64, 2048, {}, {32, 64, 128, 256, 512, 1024, 2048}, {0, 128}};
  if (quick) {
    shape = Shape{4, 16, 16, {}, {8, 16}, {0, 4}};
  }
  shape.qkv.resize(static_cast<std::size_t>(shape.capacity) * 3 * shape.d_model());
  std::uint32_t state = 2026;
  for (float& value : shape.qkv) {
    state = state * 1664525u + 1013904223u;
    value = static_cast<float>(state >> 8) / 8388608.0f - 1.0f;
  }
  return shape;
}

using Key = std::tuple<std::string, int, int, int>;  // variante, d_model, ventana, largo

}

int main(int argc, char** argv) {
  std::string model = "models/tinystories";
  std::string threads_text = "16";
  const bench::Options options = bench::parse_options(
      argc,
      argv,
      {{"--model", "CARPETA", "modelo que se mide (models/tinystories)", &model},
       {"--threads", "N", "hilos de la version de CPU repartida (16)", &threads_text}});
  const engine::Weights weights = bench::load_model(options, model);
  const int available = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  const int threads =
      std::max(1, std::min(options.quick ? 2 : std::atoi(threads_text.c_str()), available));
  engine::ThreadPool pool(threads);

  bench::Report report("gpu_attention",
                       "cuanto tarda la atencion en la GPU segun el largo, completa y con ventana",
                       options,
                       bench::gpu_environment());
  bench::describe_model(weights.config());

  std::map<Key, double> medians;
  bench::Accuracy accuracy;
  const std::vector<Shape> shapes = {trained_shape(weights, options.quick),
                                     scaling_shape(options.quick)};
  for (const Shape& shape : shapes) {
    const int d = shape.d_model();
    const std::size_t cache = static_cast<std::size_t>(shape.capacity) * d;
    std::vector<float> keys(cache);
    std::vector<float> values(cache);
    cpu::store_keys_values(shape.qkv.data(),
                           keys.data(),
                           values.data(),
                           shape.capacity,
                           0,
                           shape.n_heads,
                           shape.head_dim,
                           shape.capacity);
    Buffer<float> device_qkv(shape.qkv.data(), shape.qkv.size());
    const Buffer<float> device_keys(keys.data(), keys.size());
    const Buffer<float> device_values(values.data(), values.size());
    const Buffer<float> device_scores(gpu::attention_scores_size(shape.capacity, 0, shape.n_heads));
    const Buffer<float> device_out(cache);
    std::vector<float> expected(cache);
    std::vector<float> out(cache);

    for (const int window : shape.windows) {
      for (const int length : shape.lengths) {
        if (window >= length) {
          continue;  // seria la atencion completa otra vez
        }
        const std::size_t written = static_cast<std::size_t>(length) * d;
        const std::string params = "d_model=" + std::to_string(d) +
                                   " window=" + std::to_string(window) +
                                   " tokens=" + std::to_string(length);
        const auto record = [&](const std::string& variant, const bench::Stats& stats) {
          const bool many = variant == "cpu_mt";
          report.add(
              variant, many ? params + " threads=" + std::to_string(threads) : params, stats);
          medians[{variant, d, window, length}] = stats.median_us;
        };

        record("cpu_seq", bench::measure_cpu(options, [&] {
                 cpu::attention(shape.qkv.data(),
                                3 * d,
                                keys.data(),
                                values.data(),
                                expected.data(),
                                length,
                                0,
                                shape.n_heads,
                                shape.head_dim,
                                shape.capacity,
                                window);
               }));
        record("cpu_mt", bench::measure_cpu(options, [&] {
                 cpu_mt::attention(pool,
                                   shape.qkv.data(),
                                   3 * d,
                                   keys.data(),
                                   values.data(),
                                   out.data(),
                                   length,
                                   0,
                                   shape.n_heads,
                                   shape.head_dim,
                                   shape.capacity,
                                   window,
                                   1);
               }));
        if (!std::equal(out.begin(),
                        out.begin() + static_cast<std::ptrdiff_t>(written),
                        expected.begin())) {
          std::fprintf(stderr, "cpu_mt %s: no da lo mismo que cpu_seq\n", params.c_str());
          return 1;
        }

        const auto scores = [&] {
          gpu::attention_scores(device_qkv.data(),
                                3 * d,
                                device_keys.data(),
                                device_scores.data(),
                                length,
                                0,
                                shape.n_heads,
                                shape.head_dim,
                                shape.capacity,
                                window);
        };
        // Trabaja en el lugar: medido solo, se aplica una y otra vez sobre su
        // propio resultado. Hace las mismas cuentas sobre otros valores.
        const auto softmax = [&] {
          gpu::attention_softmax(device_scores.data(), length, 0, shape.n_heads, window);
        };
        const auto mix = [&] {
          gpu::attention_mix(device_scores.data(),
                             device_values.data(),
                             device_out.data(),
                             length,
                             0,
                             shape.n_heads,
                             shape.head_dim,
                             shape.capacity,
                             window);
        };
        const auto attention = [&] {
          gpu::attention(device_qkv.data(),
                         3 * d,
                         device_keys.data(),
                         device_values.data(),
                         device_scores.data(),
                         device_out.data(),
                         length,
                         0,
                         shape.n_heads,
                         shape.head_dim,
                         shape.capacity,
                         window);
        };
        // Solo los kernels: las claves y los valores ya estan en la GPU.
        record("gpu_naive", bench::measure_gpu(options, attention));
        device_out.download(out.data(), written);
        bench::check("gpu_naive " + params, out.data(), expected.data(), written, false, accuracy);
        record("gpu_naive_scores", bench::measure_gpu(options, scores));
        record("gpu_naive_softmax", bench::measure_gpu(options, softmax));
        record("gpu_naive_mix", bench::measure_gpu(options, mix));
        // Las versiones en un solo kernel, sin la matriz de puntajes.
        using Fused = void (*)(
            const float*, int, const float*, const float*, float*, int, int, int, int, int, int);
        const std::pair<const char*, Fused> fused[] = {{"gpu_fused", gpu::opt::attention_fused},
                                                       {"gpu_split", gpu::opt::attention_split}};
        for (const auto& [name, run] : fused) {
          const Fused kernel = run;
          record(name, bench::measure_gpu(options, [&] {
                   kernel(device_qkv.data(),
                          3 * d,
                          device_keys.data(),
                          device_values.data(),
                          device_out.data(),
                          length,
                          0,
                          shape.n_heads,
                          shape.head_dim,
                          shape.capacity,
                          window);
                 }));
          device_out.download(out.data(), written);
          bench::check(std::string(name) + " " + params,
                       out.data(),
                       expected.data(),
                       written,
                       false,
                       accuracy);
        }
        // De extremo a extremo: sube qkv, se guardan las claves y los valores,
        // corre la atencion y baja su salida.
        record("gpu_naive_e2e", bench::measure_gpu(options, [&] {
                 device_qkv.upload(shape.qkv.data(), 3 * written);
                 gpu::store_keys_values(device_qkv.data(),
                                        device_keys.data(),
                                        device_values.data(),
                                        length,
                                        0,
                                        shape.n_heads,
                                        shape.head_dim,
                                        shape.capacity);
                 attention();
                 device_out.download(out.data(), written);
               }));
        bench::check(
            "gpu_naive_e2e " + params, out.data(), expected.data(), written, false, accuracy);
      }
    }
  }

  std::printf(
      "\nmedianas en microsegundos; las dos ultimas columnas son cuantas veces mas rapida\n"
      "que la mejor CPU es la GPU: solo los kernels y con sus copias\n"
      "%8s %8s %7s %12s %12s %11s %11s %11s %11s %11s %11s %11s %8s %8s\n",
      "d_model",
      "ventana",
      "tokens",
      "cpu_seq",
      "cpu_mt",
      "gpu_naive",
      "puntajes",
      "softmax",
      "mezcla",
      "con copias",
      "fusionada",
      "repartida",
      "kernels",
      "copias");
  for (const Shape& shape : shapes) {
    const int d = shape.d_model();
    for (const int window : shape.windows) {
      for (const int length : shape.lengths) {
        if (window >= length) {
          continue;
        }
        const auto median = [&](const char* variant) {
          return medians.at({variant, d, window, length});
        };
        const double best = std::min(median("cpu_seq"), median("cpu_mt"));
        std::printf("%8d %8d %7d", d, window, length);
        for (const char* variant : {"cpu_seq", "cpu_mt"}) {
          std::printf(" %12.2f", median(variant));
        }
        for (const char* variant : {"gpu_naive",
                                    "gpu_naive_scores",
                                    "gpu_naive_softmax",
                                    "gpu_naive_mix",
                                    "gpu_naive_e2e",
                                    "gpu_fused",
                                    "gpu_split"}) {
          std::printf(" %11.2f", median(variant));
        }
        std::printf(" %8.2f %8.2f\n", best / median("gpu_naive"), best / median("gpu_naive_e2e"));
      }
    }
  }
  std::printf("\nmayor diferencia con la CPU: %.3g, sobre valores de hasta %.3g\n",
              accuracy.error,
              accuracy.largest);
  if (options.quick) {
    std::printf("aviso: --quick usa tamanos minimos, no los del modelo\n");
  }
  if (!BY_BACKEND(true, false)) {
    std::printf("aviso: esto es la emulacion en CPU; sus tiempos no dicen nada de una GPU\n");
  }
  return 0;
}
