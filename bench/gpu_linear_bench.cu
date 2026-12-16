// La capa lineal en la GPU, un paso de optimizacion por vez: la primera version
// y los tres pasos de gpu_opt_kernels.h, segun la cantidad de filas. Con las
// capas del modelo entrenado y con la mas grande de los modelos del enunciado,
// de 1024 a 4096, con pesos al azar.

#include <cstddef>
#include <cstdint>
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
#include "src/engine/cpu_kernels.h"
#include "src/engine/gpu_buffer.h"
#include "src/engine/gpu_kernels.h"
#include "src/engine/gpu_opt_kernels.h"
#include "src/engine/weights.h"

namespace {

namespace cpu = engine::cpu;
namespace gpu = engine::gpu;
using gpu::Buffer;

using Linear =
    void (*)(const float*, const float*, const float*, float*, int, int, int, gpu::opt::Finish);

void naive(const float* x,
           const float* weight,
           const float* bias,
           float* y,
           int rows,
           int in,
           int out,
           gpu::opt::Finish) {
  gpu::linear(x, weight, bias, y, rows, in, out);
}

struct Variant {
  const char* name;
  Linear run;
};

const Variant VARIANTS[] = {{"naive", naive},
                            {"warp", gpu::opt::linear_warp},
                            {"tiled", gpu::opt::linear_tiled},
                            {"registers", gpu::opt::linear_registers}};

struct Shape {
  std::string name;
  int in;
  int out;
  std::vector<float> weight;  // [out x in]
  std::vector<int> row_counts;
};

std::vector<float> pseudo_random(std::size_t count, std::uint32_t seed) {
  std::vector<float> values(count);
  std::uint32_t state = seed;
  for (float& value : values) {
    state = state * 1664525u + 1013904223u;
    value = static_cast<float>(state >> 8) / 8388608.0f - 1.0f;
  }
  return values;
}

}

int main(int argc, char** argv) {
  std::string model = "models/tinystories";
  const bench::Options options = bench::parse_options(
      argc, argv, {{"--model", "CARPETA", "modelo que se mide (models/tinystories)", &model}});
  const engine::Weights weights = bench::load_model(options, model);
  const engine::LayerWeights& layer = weights.layer(0);
  const int d = weights.config().d_model;
  const auto trained = [&](const char* name, const float* matrix, int in, int out) {
    const std::size_t size = static_cast<std::size_t>(in) * out;
    return Shape{name, in, out, {matrix, matrix + size}, {1, 2, 4, 8, 16, 32, 64, 128, 256}};
  };
  std::vector<Shape> shapes = {trained("fc1", layer.fc1_weight, d, 4 * d),
                               trained("fc2", layer.fc2_weight, 4 * d, d),
                               trained("proj", layer.proj_weight, d, d)};
  if (options.quick) {
    for (Shape& shape : shapes) {
      shape.row_counts = {1, 32};
    }
  } else {
    shapes.push_back(
        {"big", 1024, 4096, pseudo_random(std::size_t{1024} * 4096, 5), {1, 16, 64, 512, 2048}});
  }

  bench::Report report("gpu_linear",
                       "cuanto aporta cada paso de optimizacion de la capa lineal en la GPU",
                       options,
                       bench::gpu_environment());
  bench::Accuracy accuracy;
  std::map<std::pair<std::string, std::pair<std::string, int>>, double> medians;
  for (const Shape& shape : shapes) {
    const int max_rows = shape.row_counts.back();
    const std::vector<float> x = pseudo_random(static_cast<std::size_t>(max_rows) * shape.in, 9);
    const std::vector<float> bias = pseudo_random(static_cast<std::size_t>(shape.out), 11);
    const Buffer<float> device_x(x.data(), x.size());
    const Buffer<float> device_weight(shape.weight.data(), shape.weight.size());
    const Buffer<float> device_bias(bias.data(), bias.size());
    const std::size_t cells = static_cast<std::size_t>(max_rows) * shape.out;
    const Buffer<float> device_y(cells);
    std::vector<float> weight_t(shape.weight.size());
    cpu::transpose(shape.weight.data(), weight_t.data(), shape.out, shape.in);
    std::vector<float> expected(cells);
    cpu::linear_axpy_blocked(
        x.data(), weight_t.data(), bias.data(), expected.data(), max_rows, shape.in, shape.out);
    std::vector<float> y(cells);
    for (const int rows : shape.row_counts) {
      for (const Variant& variant : VARIANTS) {
        const std::string params = "shape=" + shape.name + " rows=" + std::to_string(rows);
        const bench::Stats stats = bench::measure_gpu(options, [&] {
          variant.run(device_x.data(),
                      device_weight.data(),
                      device_bias.data(),
                      device_y.data(),
                      rows,
                      shape.in,
                      shape.out,
                      gpu::opt::Finish::Write);
        });
        report.add(variant.name, params, stats);
        medians[{variant.name, {shape.name, rows}}] = stats.median_us;
        const std::size_t written = static_cast<std::size_t>(rows) * shape.out;
        device_y.download(y.data(), written);
        bench::check(std::string(variant.name) + " " + params,
                     y.data(),
                     expected.data(),
                     written,
                     false,
                     accuracy);
      }
    }
  }

  std::printf("\nmedianas en microsegundos y, al lado, GFLOP/s\n%-6s %6s", "capa", "filas");
  for (const Variant& variant : VARIANTS) {
    std::printf(" %11s %7s", variant.name, "");
  }
  std::printf("\n");
  for (const Shape& shape : shapes) {
    for (const int rows : shape.row_counts) {
      std::printf("%-6s %6d", shape.name.c_str(), rows);
      for (const Variant& variant : VARIANTS) {
        const double us = medians.at({variant.name, {shape.name, rows}});
        std::printf(" %11.2f %7.0f", us, 2.0 * rows * shape.in * shape.out / us / 1e3);
      }
      std::printf("\n");
    }
  }
  std::printf("\nmayor diferencia con la CPU: %.3g, sobre valores de hasta %.3g\n",
              accuracy.error,
              accuracy.largest);
  if (!BY_BACKEND(true, false)) {
    std::printf("aviso: esto es la emulacion en CPU; sus tiempos no dicen nada de una GPU\n");
  }
  return 0;
}
