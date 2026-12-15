// Cuanto tarda una capa lineal segun como se escriba el producto, en un hilo y
// con las mismas opciones del compilador: la forma directa y tres pasos de
// optimizacion. Se mide con las cuatro formas de matriz que usa el modelo, sobre
// los pesos de su primera capa.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "bench/engine_model.h"
#include "bench/harness.h"
#include "src/engine/cpu_kernels.h"
#include "src/engine/weights.h"

namespace {

namespace cpu = engine::cpu;

struct Shape {
  std::string name;
  const float* weight;  // [out x in]
  const float* bias;
  int in;
  int out;
};

using Kernel = void (*)(const float*, const float*, const float*, float*, int, int, int);

struct Variant {
  std::string name;
  Kernel kernel;
  bool transposed;  // recibe la matriz traspuesta
  bool exact;       // da el resultado identico al de la referencia
};

// Valores entre -1 y 1, siempre los mismos.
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
  const engine::Config& config = weights.config();
  const engine::LayerWeights& layer = weights.layer(0);
  const int d = config.d_model;
  const int max_rows = config.context;

  const std::vector<Shape> shapes = {
      {"qkv", layer.qkv_weight, layer.qkv_bias, d, 3 * d},
      {"proj", layer.proj_weight, layer.proj_bias, d, d},
      {"fc1", layer.fc1_weight, layer.fc1_bias, d, 4 * d},
      {"fc2", layer.fc2_weight, layer.fc2_bias, 4 * d, d},
  };
  const std::vector<Variant> variants = {
      {"reference", cpu::linear, false, true},
      {"unrolled", cpu::linear_unrolled, false, false},
      {"axpy", cpu::linear_axpy, true, true},
      {"axpy_blocked", cpu::linear_axpy_blocked, true, true},
  };
  std::vector<int> row_counts;
  for (int rows = 1; rows < max_rows; rows *= 4) {
    row_counts.push_back(rows);
  }
  row_counts.push_back(max_rows);

  bench::Report report("linear",
                       "cuanto tarda una capa lineal segun como se escriba el producto",
                       options,
                       bench::host_environment());
  bench::describe_model(config);

  // GFLOP/s por (variante, forma, filas): 2 operaciones por peso y por fila.
  std::map<std::pair<std::string, std::string>, std::map<int, double>> rates;
  // Mayor diferencia con la referencia de cada variante, relativa al mayor valor.
  std::map<std::string, double> differences;
  for (const Shape& shape : shapes) {
    const std::size_t weight_count = static_cast<std::size_t>(shape.in) * shape.out;
    std::vector<float> weight_t(weight_count);
    cpu::transpose(shape.weight, weight_t.data(), shape.out, shape.in);
    const std::vector<float> x = pseudo_random(static_cast<std::size_t>(max_rows) * shape.in, 11);
    std::vector<float> expected(static_cast<std::size_t>(max_rows) * shape.out);
    std::vector<float> y(expected.size());

    for (const int rows : row_counts) {
      const std::size_t cells = static_cast<std::size_t>(rows) * shape.out;
      cpu::linear(x.data(), shape.weight, shape.bias, expected.data(), rows, shape.in, shape.out);
      for (const Variant& variant : variants) {
        const float* matrix = variant.transposed ? weight_t.data() : shape.weight;
        const bench::Stats stats = bench::measure_cpu(options, [&] {
          variant.kernel(x.data(), matrix, shape.bias, y.data(), rows, shape.in, shape.out);
        });

        // En la misma corrida: da lo mismo que la referencia. Identico, salvo
        // la variante que suma en otro orden.
        float worst = 0.f;
        float largest = 0.f;
        bool identical = true;
        for (std::size_t i = 0; i < cells; ++i) {
          const float error = y[i] > expected[i] ? y[i] - expected[i] : expected[i] - y[i];
          const float size = expected[i] < 0.f ? -expected[i] : expected[i];
          worst = error > worst ? error : worst;
          largest = size > largest ? size : largest;
          identical = identical && y[i] == expected[i];
        }
        if ((variant.exact && !identical) || worst > 1e-4f * largest) {
          std::fprintf(stderr,
                       "%s shape=%s rows=%d: no da lo mismo que la referencia (error %.2e)\n",
                       variant.name.c_str(),
                       shape.name.c_str(),
                       rows,
                       static_cast<double>(worst));
          return 1;
        }

        const double relative = largest > 0.f ? static_cast<double>(worst) / largest : 0.0;
        differences[variant.name] = std::max(differences[variant.name], relative);
        report.add(variant.name, "shape=" + shape.name + " rows=" + std::to_string(rows), stats);
        rates[{variant.name, shape.name}][rows] =
            2.0 * rows * static_cast<double>(weight_count) / stats.median_us / 1e3;
      }
    }
  }

  for (const int rows : {1, max_rows}) {
    std::printf("\nGFLOP/s con %d fila%s, medianas\n%-14s", rows, rows == 1 ? "" : "s", "variante");
    for (const Shape& shape : shapes) {
      std::printf(" %10s", shape.name.c_str());
    }
    std::printf("   veces mas rapido que reference\n");
    for (const Variant& variant : variants) {
      std::printf("%-14s", variant.name.c_str());
      double low = 0.0;
      double high = 0.0;
      for (const Shape& shape : shapes) {
        const double rate = rates.at({variant.name, shape.name}).at(rows);
        const double ratio = rate / rates.at({"reference", shape.name}).at(rows);
        low = low == 0.0 || ratio < low ? ratio : low;
        high = ratio > high ? ratio : high;
        std::printf(" %10.2f", rate);
      }
      std::printf("   de %.1f a %.1f\n", low, high);
    }
  }
  std::printf("\nmayor diferencia con reference, relativa al mayor valor de la salida\n");
  for (const Variant& variant : variants) {
    std::printf("%-14s %.1e\n", variant.name.c_str(), differences[variant.name]);
  }
  if (options.quick) {
    std::printf("aviso: --quick usa un modelo minimo con pesos al azar, no el entrenado\n");
  }
  return 0;
}
