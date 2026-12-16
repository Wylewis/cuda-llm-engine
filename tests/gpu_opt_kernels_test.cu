// Los kernels optimizados contra los de CPU. Suman en otro orden que la CPU,
// asi que se comparan con tolerancia tambien en la emulacion. La de cada salida
// sale de cuantos redondeos caben en su cuenta, en cualquier orden.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "cuda_compat.h"
#include "expect.h"
#include "src/engine/cpu_kernels.h"
#include "src/engine/gpu_buffer.h"
#include "src/engine/gpu_opt_kernels.h"

namespace {

namespace cpu = engine::cpu;
namespace opt = engine::gpu::opt;
using engine::gpu::Buffer;

// El error relativo maximo de redondear una operacion en float: 2^-24.
constexpr double ROUNDING = 5.9604644775390625e-8;

double accumulated(int n) {
  return n * ROUNDING / (1.0 - n * ROUNDING);
}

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

Buffer<float> on_device(const std::vector<float>& values) {
  return Buffer<float>(values.data(), values.size());
}

constexpr float UNTOUCHED = 99.f;
constexpr std::size_t MARGIN = 300;

using Linear = void (*)(const float*, const float*, const float*, float*, int, int, int);

struct Variant {
  const char* name;
  Linear run;
  double share = 0.0;  // la mayor diferencia como parte de su tolerancia
};

void test_linear() {
  Variant variants[] = {{"linear_warp", opt::linear_warp},
                        {"linear_tiled", opt::linear_tiled},
                        {"linear_registers", opt::linear_registers},
                        {"linear", opt::linear}};

  struct Case {
    int rows;
    int in;
    int out;
  };

  // Menos entradas que un warp, tramos incompletos, y filas y salidas que no
  // completan un cuadrado o pasan de uno.
  const Case cases[] = {
      {1, 1, 1}, {1, 70, 3}, {3, 32, 17}, {5, 33, 64}, {16, 64, 16}, {17, 40, 70}, {70, 8, 65}};
  std::uint32_t seed = 100;
  for (const Case& c : cases) {
    const std::size_t size = static_cast<std::size_t>(c.rows * c.out);
    const std::vector<float> x = pseudo_random(static_cast<std::size_t>(c.rows * c.in), ++seed);
    const std::vector<float> weight = pseudo_random(static_cast<std::size_t>(c.out * c.in), ++seed);
    const std::vector<float> bias = pseudo_random(static_cast<std::size_t>(c.out), ++seed);
    const Buffer<float> device_x = on_device(x);
    const Buffer<float> device_weight = on_device(weight);
    const Buffer<float> device_bias = on_device(bias);
    for (const bool with_bias : {true, false}) {
      std::vector<float> expected(size);
      cpu::linear(x.data(),
                  weight.data(),
                  with_bias ? bias.data() : nullptr,
                  expected.data(),
                  c.rows,
                  c.in,
                  c.out);
      for (Variant& variant : variants) {
        std::vector<float> y(size + MARGIN, UNTOUCHED);
        const Buffer<float> device_y = on_device(y);
        variant.run(device_x.data(),
                    device_weight.data(),
                    with_bias ? device_bias.data() : nullptr,
                    device_y.data(),
                    c.rows,
                    c.in,
                    c.out);
        device_y.download(y.data(), y.size());
        bool matches = true;
        for (int r = 0; r < c.rows; ++r) {
          for (int o = 0; o < c.out; ++o) {
            double magnitude =
                with_bias ? std::fabs(static_cast<double>(bias[static_cast<std::size_t>(o)])) : 0.0;
            for (int i = 0; i < c.in; ++i) {
              magnitude +=
                  std::fabs(static_cast<double>(x[static_cast<std::size_t>(r * c.in + i)]) *
                            static_cast<double>(weight[static_cast<std::size_t>(o * c.in + i)]));
            }
            const std::size_t index = static_cast<std::size_t>(r * c.out + o);
            const double tolerance = 2.0 * accumulated(c.in + 1) * magnitude;
            const double error =
                std::fabs(static_cast<double>(y[index]) - static_cast<double>(expected[index]));
            matches = matches && error <= tolerance;
            variant.share = std::max(variant.share, error / tolerance);
          }
        }
        EXPECT_TRUE(matches);
        EXPECT_TRUE(
            std::all_of(y.begin() + static_cast<std::ptrdiff_t>(size), y.end(), [](float value) {
              return value == UNTOUCHED;
            }));
      }
    }
  }
  for (const Variant& variant : variants) {
    variant.run(nullptr, nullptr, nullptr, nullptr, 0, 8, 16);
    std::printf("%-18s hasta el %.2g %% de su tolerancia\n", variant.name, 100.0 * variant.share);
  }
  EXPECT_TRUE(cudaGetLastError() == cudaSuccess);
}

}

int main() {
  std::printf("backend: %s\n", CUDA_BACKEND);
  test_linear();
  return test::finish("gpu_opt_kernels_test");
}
