#include <cstddef>
#include <cstdio>
#include <vector>

#include "cuda_compat.h"
#include "expect.h"

__global__ void scaled_sum_kernel(
    const float* a, const float* b, float scale, float* out, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    out[i] = a[i] + scale * b[i];
  }
}

void scaled_sum_cpu(const float* a, const float* b, float scale, float* out, int count) {
  for (int i = 0; i < count; ++i) {
    out[i] = a[i] + scale * b[i];
  }
}

int main() {
  constexpr int COUNT = 1000;
  constexpr int BLOCK_SIZE = 128;
  constexpr float SCALE = 0.5f;
  // a + scale * b puede fundirse en una sola instruccion (FMA) en un lado y no
  // en el otro, y entonces el ultimo bit difiere: se compara con tolerancia.
  constexpr float TOLERANCE = 1e-6f;

  std::vector<float> a(COUNT);
  std::vector<float> b(COUNT);
  for (int i = 0; i < COUNT; ++i) {
    a[i] = 0.001f * static_cast<float>(i);
    b[i] = 1.f - 0.002f * static_cast<float>(i);
  }

  std::vector<float> expected(COUNT);
  scaled_sum_cpu(a.data(), b.data(), SCALE, expected.data(), COUNT);

  const std::size_t bytes = COUNT * sizeof(float);
  float* device_a = nullptr;
  float* device_b = nullptr;
  float* device_out = nullptr;
  CHECK(cudaMalloc(&device_a, bytes));
  CHECK(cudaMalloc(&device_b, bytes));
  CHECK(cudaMalloc(&device_out, bytes));
  CHECK(cudaMemcpy(device_a, a.data(), bytes, cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(device_b, b.data(), bytes, cudaMemcpyHostToDevice));

  // COUNT no es multiplo de BLOCK_SIZE: el ultimo bloque tiene hilos de sobra
  // y el `if (i < count)` del kernel es lo que evita que escriban fuera.
  launch(scaled_sum_kernel,
         dim3(cdiv(COUNT, BLOCK_SIZE)),
         dim3(BLOCK_SIZE),
         device_a,
         device_b,
         SCALE,
         device_out,
         COUNT);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());

  std::vector<float> actual(COUNT);
  CHECK(cudaMemcpy(actual.data(), device_out, bytes, cudaMemcpyDeviceToHost));
  CHECK(cudaFree(device_a));
  CHECK(cudaFree(device_b));
  CHECK(cudaFree(device_out));

  const float error = test::max_abs_error(actual.data(), expected.data(), COUNT);
  std::printf("backend: %s | %d elementos | error maximo %g (tolerancia %g)\n",
              CUDA_BACKEND,
              COUNT,
              error,
              TOLERANCE);
  EXPECT_TRUE(error <= TOLERANCE);

  return test::finish("toolchain_test");
}
