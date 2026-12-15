// Cada operacion repartida entre hilos contra la misma en un hilo. No alcanza
// con que se parezcan: cada salida la calcula un solo hilo con las mismas
// sumas, asi que el resultado tiene que ser identico.

#include <cstddef>
#include <cstdint>
#include <vector>

#include "expect.h"
#include "src/engine/cpu_kernels.h"
#include "src/engine/cpu_mt_kernels.h"
#include "src/engine/thread_pool.h"

namespace {

namespace cpu = engine::cpu;
namespace cpu_mt = engine::cpu_mt;
using engine::ThreadPool;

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

const int THREAD_COUNTS[] = {1, 2, 3, 4, 7};

void test_linear() {
  std::uint32_t seed = 300;
  for (const int threads : THREAD_COUNTS) {
    ThreadPool pool(threads);
    for (const int in : {3, 8, 33}) {
      for (const int out : {1, 5, 17, 64}) {
        for (const int rows : {1, 3, 4, 9, 32}) {
          const std::vector<float> x = pseudo_random(static_cast<std::size_t>(rows * in), ++seed);
          const std::vector<float> weight =
              pseudo_random(static_cast<std::size_t>(out * in), ++seed);
          const std::vector<float> bias = pseudo_random(static_cast<std::size_t>(out), ++seed);
          std::vector<float> weight_t(weight.size());
          cpu::transpose(weight.data(), weight_t.data(), out, in);

          for (const float* b : {bias.data(), static_cast<const float*>(nullptr)}) {
            const std::size_t size = static_cast<std::size_t>(rows * out);
            std::vector<float> expected(size);
            cpu::linear(x.data(), weight.data(), b, expected.data(), rows, in, out);
            for (const int grain : {1, 4, 16}) {
              std::vector<float> by_rows(size, 99.f);
              std::vector<float> by_outputs(size, 99.f);
              cpu_mt::linear_by_rows(
                  pool, x.data(), weight_t.data(), b, by_rows.data(), rows, in, out, grain);
              cpu_mt::linear_by_outputs(
                  pool, x.data(), weight_t.data(), b, by_outputs.data(), rows, in, out, grain);
              EXPECT_TRUE(by_rows == expected);
              EXPECT_TRUE(by_outputs == expected);
            }
          }
        }
      }
    }
  }
}

void test_attention() {
  struct Case {
    int rows;
    int first_pos;
    int n_heads;
    int head_dim;
    int window;
  };

  const Case cases[] = {
      {1, 0, 1, 4, 0},
      {1, 9, 4, 8, 0},
      {7, 0, 2, 4, 0},
      {7, 3, 3, 5, 0},
      {12, 0, 4, 8, 0},
      {12, 0, 4, 8, 3},
      {5, 20, 2, 16, 6},
  };
  std::uint32_t seed = 500;
  for (const int threads : THREAD_COUNTS) {
    ThreadPool pool(threads);
    for (const Case& c : cases) {
      const int d_model = c.n_heads * c.head_dim;
      const int capacity = c.first_pos + c.rows;
      const std::size_t cache = static_cast<std::size_t>(capacity) * d_model;
      const std::vector<float> queries =
          pseudo_random(static_cast<std::size_t>(c.rows) * 3 * d_model, ++seed);
      const std::vector<float> keys = pseudo_random(cache, ++seed);
      const std::vector<float> values = pseudo_random(cache, ++seed);
      std::vector<float> expected(static_cast<std::size_t>(c.rows) * d_model);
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
      for (const int grain : {1, 2, 5}) {
        std::vector<float> out(expected.size(), 99.f);
        cpu_mt::attention(pool,
                          queries.data(),
                          3 * d_model,
                          keys.data(),
                          values.data(),
                          out.data(),
                          c.rows,
                          c.first_pos,
                          c.n_heads,
                          c.head_dim,
                          capacity,
                          c.window,
                          grain);
        EXPECT_TRUE(out == expected);
      }
    }
  }
}

void test_gelu() {
  for (const int threads : THREAD_COUNTS) {
    ThreadPool pool(threads);
    for (const std::size_t count :
         {std::size_t{1}, std::size_t{7}, std::size_t{64}, std::size_t{1000}}) {
      std::vector<float> expected = pseudo_random(count, 700);
      for (float& value : expected) {
        value *= 4.f;
      }
      const std::vector<float> input = expected;
      cpu::gelu(expected.data(), count);
      for (const int grain : {1, 16, 300}) {
        std::vector<float> x = input;
        cpu_mt::gelu(pool, x.data(), count, grain);
        EXPECT_TRUE(x == expected);
      }
    }
  }
}

void test_layer_norm() {
  std::uint32_t seed = 900;
  for (const int threads : THREAD_COUNTS) {
    ThreadPool pool(threads);
    for (const int width : {1, 5, 16}) {
      for (const int rows : {1, 2, 9, 40}) {
        const std::vector<float> x = pseudo_random(static_cast<std::size_t>(rows * width), ++seed);
        const std::vector<float> weight = pseudo_random(static_cast<std::size_t>(width), ++seed);
        const std::vector<float> bias = pseudo_random(static_cast<std::size_t>(width), ++seed);
        std::vector<float> expected(x.size());
        cpu::layer_norm(x.data(), weight.data(), bias.data(), expected.data(), rows, width);
        for (const int grain : {1, 3, 8}) {
          std::vector<float> y(x.size(), 99.f);
          cpu_mt::layer_norm(
              pool, x.data(), weight.data(), bias.data(), y.data(), rows, width, grain);
          EXPECT_TRUE(y == expected);
        }
      }
    }
  }
}

}

int main() {
  test_linear();
  test_attention();
  test_gelu();
  test_layer_norm();
  return test::finish("cpu_mt_kernels_test");
}
