// Los kernels optimizados contra los de CPU. Suman en otro orden que la CPU,
// asi que se comparan con tolerancia tambien en la emulacion. La de cada salida
// sale de cuantos redondeos caben en su cuenta, en cualquier orden.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "cuda_compat.h"
#include "expect.h"
#include "gpu_compare.h"
#include "src/engine/cpu_kernels.h"
#include "src/engine/gpu_buffer.h"
#include "src/engine/gpu_opt_kernels.h"

namespace {

namespace cpu = engine::cpu;
namespace opt = engine::gpu::opt;
using engine::gpu::Buffer;
using opt::Finish;
using test::accumulated;
using test::on_device;
using test::pseudo_random;
using test::ROUNDING;

constexpr float UNTOUCHED = 99.f;
constexpr std::size_t MARGIN = 300;

using Linear = void (*)(const float*, const float*, const float*, float*, int, int, int, Finish);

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
                    c.out,
                    Finish::Write);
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
    variant.run(nullptr, nullptr, nullptr, nullptr, 0, 8, 16, Finish::Write);
    std::printf("%-18s hasta el %.2g %% de su tolerancia\n", variant.name, 100.0 * variant.share);
  }
  EXPECT_TRUE(cudaGetLastError() == cudaSuccess);
}

// Con Add o Gelu da lo mismo que Write seguido de la suma o de la GELU: es el
// mismo calculo, salvo que la GPU funda la ultima multiplicacion.
void test_finish() {
  constexpr int ROWS = 5;
  constexpr int IN = 40;
  constexpr int OUT = 18;
  const std::size_t size = std::size_t{ROWS} * OUT;
  const Buffer<float> x = on_device(pseudo_random(std::size_t{ROWS} * IN, 300));
  const Buffer<float> weight = on_device(pseudo_random(std::size_t{OUT} * IN, 301));
  const Buffer<float> bias = on_device(pseudo_random(OUT, 302));
  const std::vector<float> before = pseudo_random(size, 303);
  for (const Linear run : {opt::linear_warp, opt::linear_tiled, opt::linear_registers}) {
    std::vector<float> written(size);
    const Buffer<float> y(size);
    run(x.data(), weight.data(), bias.data(), y.data(), ROWS, IN, OUT, Finish::Write);
    y.download(written.data(), size);
    std::vector<float> activated = written;
    cpu::gelu(activated.data(), size);

    std::vector<float> actual(size);
    run(x.data(), weight.data(), bias.data(), y.data(), ROWS, IN, OUT, Finish::Gelu);
    y.download(actual.data(), size);
    EXPECT_TRUE(test::max_abs_error(actual.data(), activated.data(), static_cast<int>(size)) <=
                2e-6f);

    const Buffer<float> sum = on_device(before);
    run(x.data(), weight.data(), bias.data(), sum.data(), ROWS, IN, OUT, Finish::Add);
    sum.download(actual.data(), size);
    for (std::size_t i = 0; i < size; ++i) {
      written[i] += before[i];
    }
    EXPECT_TRUE(test::max_abs_error(actual.data(), written.data(), static_cast<int>(size)) <=
                2e-6f);
  }
}

void test_layer_norm() {
  double share = 0.0;
  std::uint32_t seed = 400;
  for (const int width : {1, 5, 32, 70}) {
    for (const int rows : {1, 3, 20}) {
      const std::size_t size = static_cast<std::size_t>(rows * width);
      std::vector<float> x = pseudo_random(size, ++seed);
      if (rows > 1) {
        // Una fila constante: su varianza es cero y la salida es el bias.
        std::fill(x.end() - width, x.end(), 0.75f);
      }
      const std::vector<float> weight = pseudo_random(static_cast<std::size_t>(width), ++seed);
      const std::vector<float> bias = pseudo_random(static_cast<std::size_t>(width), ++seed);
      std::vector<float> expected(size);
      cpu::layer_norm(x.data(), weight.data(), bias.data(), expected.data(), rows, width);
      const Buffer<float> device_x = on_device(x);
      const Buffer<float> device_weight = on_device(weight);
      const Buffer<float> device_bias = on_device(bias);
      const Buffer<float> device_y = on_device(std::vector<float>(size + MARGIN, UNTOUCHED));
      opt::layer_norm(
          device_x.data(), device_weight.data(), device_bias.data(), device_y.data(), rows, width);
      std::vector<float> y(size + MARGIN);
      device_y.download(y.data(), y.size());
      bool matches = true;
      for (std::size_t i = 0; i < size; ++i) {
        // Como en gpu_kernels_test, y ademas la media puede diferir: suma en
        // otro orden. Su error, dividido por la desviacion de la fila, que es
        // al menos la raiz de eps, se suma al de cada salida.
        const double product =
            std::fabs(static_cast<double>(expected[i]) -
                      static_cast<double>(bias[i % static_cast<std::size_t>(width)]));
        const std::size_t first =
            i / static_cast<std::size_t>(width) * static_cast<std::size_t>(width);
        double mean = 0.0;
        double squares = 0.0;
        for (int c = 0; c < width; ++c) {
          mean += static_cast<double>(x[first + static_cast<std::size_t>(c)]) / width;
        }
        for (int c = 0; c < width; ++c) {
          const double centered =
              static_cast<double>(x[first + static_cast<std::size_t>(c)]) - mean;
          squares += centered * centered / width;
        }
        const double shift = 2.0 * accumulated(width + 1) / std::sqrt(squares + 1e-5);
        const double tolerance =
            accumulated(width + 9) * (product + std::fabs(static_cast<double>(expected[i]))) +
            2.0 * shift * (1.0 + product);
        const double error =
            std::fabs(static_cast<double>(y[i]) - static_cast<double>(expected[i]));
        matches = matches && error <= tolerance;
        share = std::max(share, error / tolerance);
      }
      EXPECT_TRUE(matches);
      EXPECT_TRUE(
          std::all_of(y.begin() + static_cast<std::ptrdiff_t>(size), y.end(), [](float value) {
            return value == UNTOUCHED;
          }));
    }
  }
  std::printf("%-18s hasta el %.2g %% de su tolerancia\n", "layer_norm", 100.0 * share);
}

void test_causal_conv_add() {
  constexpr int CHANNELS = 70;
  for (const int rows : {1, 9}) {
    const std::size_t size = static_cast<std::size_t>(rows * CHANNELS);
    const std::vector<float> x = pseudo_random(size, 500);
    const std::vector<float> history = pseudo_random(std::size_t{3} * CHANNELS, 501);
    const std::vector<float> weight = pseudo_random(std::size_t{4} * CHANNELS, 502);
    const std::vector<float> bias = pseudo_random(CHANNELS, 503);
    const std::vector<float> before = pseudo_random(size, 504);
    std::vector<float> expected(size);
    cpu::causal_conv(
        x.data(), history.data(), weight.data(), bias.data(), expected.data(), rows, CHANNELS, 4);
    for (std::size_t i = 0; i < size; ++i) {
      expected[i] += before[i];
    }
    const Buffer<float> device_x = on_device(x);
    const Buffer<float> device_history = on_device(history);
    const Buffer<float> device_weight = on_device(weight);
    const Buffer<float> device_bias = on_device(bias);
    const Buffer<float> y = on_device(before);
    opt::causal_conv_add(device_x.data(),
                         device_history.data(),
                         device_weight.data(),
                         device_bias.data(),
                         y.data(),
                         rows,
                         CHANNELS,
                         4);
    std::vector<float> actual(size);
    y.download(actual.data(), size);
    EXPECT_TRUE(test::max_abs_error(actual.data(), expected.data(), static_cast<int>(size)) <=
                2e-6f);
  }
}

using Attention =
    void (*)(const float*, int, const float*, const float*, float*, int, int, int, int, int, int);

void test_attention() {
  struct Version {
    const char* name;
    Attention run;
    double share = 0.0;
  };

  Version versions[] = {{"attention_fused", opt::attention_fused},
                        {"attention_split", opt::attention_split}};
  std::uint32_t seed = 600;
  for (const test::AttentionCase& c : test::ATTENTION_CASES) {
    const int d_model = c.n_heads * c.head_dim;
    const int capacity = c.first_pos + c.rows + 2;
    const std::size_t cache = static_cast<std::size_t>(capacity * d_model);
    const std::size_t size = static_cast<std::size_t>(c.rows * d_model);
    std::vector<float> queries =
        pseudo_random(static_cast<std::size_t>(c.rows * 3 * d_model), ++seed);
    for (float& query : queries) {
      query *= 4.f;
    }
    const std::vector<float> keys = pseudo_random(cache, ++seed);
    const std::vector<float> values = pseudo_random(cache, ++seed);
    std::vector<float> expected(size);
    cpu::attention(queries.data(),
                   3 * d_model,
                   keys.data(),
                   values.data(),
                   expected.data(),
                   c.rows,
                   c.first_pos,
                   c.n_heads,
                   c.head_dim,
                   capacity,
                   c.window);
    const Buffer<float> device_queries = on_device(queries);
    const Buffer<float> device_keys = on_device(keys);
    const Buffer<float> device_values = on_device(values);
    for (Version& version : versions) {
      const Buffer<float> out = on_device(std::vector<float>(size + MARGIN, UNTOUCHED));
      version.run(device_queries.data(),
                  3 * d_model,
                  device_keys.data(),
                  device_values.data(),
                  out.data(),
                  c.rows,
                  c.first_pos,
                  c.n_heads,
                  c.head_dim,
                  capacity,
                  c.window);
      std::vector<float> actual(size + MARGIN);
      out.download(actual.data(), actual.size());
      bool matches = true;
      for (int r = 0; r < c.rows; ++r) {
        for (int h = 0; h < c.n_heads; ++h) {
          for (int j = 0; j < c.head_dim; ++j) {
            // Lo mismo que la primera version, y por cada clave el redondeo de
            // reescalar lo acumulado: una exponencial y un producto.
            const double rescaled = 12.0 * ROUNDING * (c.first_pos + r + 1);
            const double tolerance =
                test::attention_tolerance(c, queries, keys, values, capacity, r, h, j) +
                2.0 * rescaled;
            const std::size_t index = static_cast<std::size_t>(r * d_model + h * c.head_dim + j);
            const double error = std::fabs(static_cast<double>(actual[index]) -
                                           static_cast<double>(expected[index]));
            matches = matches && error <= tolerance;
            version.share = std::max(version.share, error / tolerance);
          }
        }
      }
      EXPECT_TRUE(matches);
      EXPECT_TRUE(std::all_of(
          actual.begin() + static_cast<std::ptrdiff_t>(size), actual.end(), [](float value) {
            return value == UNTOUCHED;
          }));
    }
  }
  for (const Version& version : versions) {
    std::printf("%-18s hasta el %.2g %% de su tolerancia\n", version.name, 100.0 * version.share);
  }
  // Cabezas mas anchas que las que admiten: se rechazan sin lanzar nada.
  bool rejected = false;
  try {
    opt::attention_fused(nullptr, 0, nullptr, nullptr, nullptr, 1, 0, 1, 1000, 1, 0);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  EXPECT_TRUE(rejected);
  EXPECT_TRUE(cudaGetLastError() == cudaSuccess);
}

}

int main() {
  std::printf("backend: %s\n", CUDA_BACKEND);
  test_linear();
  test_finish();
  test_layer_norm();
  test_causal_conv_add();
  test_attention();
  return test::finish("gpu_opt_kernels_test");
}
