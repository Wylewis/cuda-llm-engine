// Cuanto cuesta lanzar un kernel y copiar sus datos, frente al trabajo que
// hace, y desde que cantidad de elementos conviene la GPU. Es el piso contra
// el que se leen los demas benchmarks: en un modelo chico cada kernel hace
// poco trabajo y ese costo fijo pesa.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "cuda_compat.h"
#include "bench/gpu_clock.h"
#include "bench/harness.h"

__global__ void empty_kernel() {
}

__global__ void saxpy_kernel(float scale, const float* x, const float* y, float* out, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    out[i] = scale * x[i] + y[i];
  }
}

// noinline: si el compilador la integra en el lazo que la repite, puede ver
// que nadie lee `out` entre repeticiones y ahorrarse el trabajo que se mide.
__attribute__((noinline)) void saxpy_cpu(
    float scale, const float* x, const float* y, float* out, int count) {
  for (int i = 0; i < count; ++i) {
    out[i] = scale * x[i] + y[i];
  }
}

struct Comparison {
  int count;
  double cpu_us;
  double kernel_us;
  double end_to_end_us;
};

// Menor cantidad de elementos desde la cual la GPU gana en todos los casos
// medidos de ahi en adelante; 0 si no gana en el mas grande.
int crossover(const std::vector<Comparison>& rows, double Comparison::* gpu_us) {
  int from = 0;
  for (std::size_t i = rows.size(); i > 0 && rows[i - 1].*gpu_us < rows[i - 1].cpu_us; --i) {
    from = rows[i - 1].count;
  }
  return from;
}

void print_crossover(const char* label, int from) {
  if (from > 0) {
    std::printf("%s la GPU gana a un hilo de CPU desde n = %d\n", label, from);
  } else {
    std::printf("%s la GPU no gana a un hilo de CPU en el caso mas grande medido\n", label);
  }
}

int main(int argc, char** argv) {
  const bench::Options options = bench::parse_options(argc, argv);

  constexpr int BLOCK_SIZE = 256;
  constexpr float SCALE = 0.5f;
  constexpr float TOLERANCE = 1e-6f;
  constexpr int MIN_LOG2 = 10;
  // La emulacion ejecuta cada bloque con hilos de CPU: sirve para comprobar
  // que el benchmark corre, no para medir, y se queda en los casos chicos.
  const int max_log2 = options.quick ? MIN_LOG2 + 1 : BY_BACKEND(24, 12);
  const int max_count = 1 << max_log2;

  std::vector<float> x(max_count);
  std::vector<float> y(max_count);
  std::vector<float> out(max_count);
  for (int i = 0; i < max_count; ++i) {
    x[i] = static_cast<float>(i % 1000) * 0.001f;
    y[i] = 1.f - static_cast<float>(i % 500) * 0.002f;
  }

  const std::size_t max_bytes = static_cast<std::size_t>(max_count) * sizeof(float);
  float* device_x = nullptr;
  float* device_y = nullptr;
  float* device_out = nullptr;
  CHECK(cudaMalloc(&device_x, max_bytes));
  CHECK(cudaMalloc(&device_y, max_bytes));
  CHECK(cudaMalloc(&device_out, max_bytes));
  CHECK(cudaMemcpy(device_x, x.data(), max_bytes, cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(device_y, y.data(), max_bytes, cudaMemcpyHostToDevice));

  bench::Report report(
      "launch_overhead",
      "cuanto cuesta lanzar un kernel y copiar sus datos, frente al trabajo que hace",
      options,
      bench::gpu_environment());

  const bench::Stats empty_launch = bench::measure_gpu(options, [] {
    launch(empty_kernel, dim3(1), dim3(1));
  });
  report.add("gpu_empty_launch", "-", empty_launch);

  std::vector<Comparison> rows;
  for (int log2_count = MIN_LOG2; log2_count <= max_log2; ++log2_count) {
    const int count = 1 << log2_count;
    const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(float);
    const std::string params = "n=" + std::to_string(count);
    const dim3 grid(cdiv(count, BLOCK_SIZE));
    const dim3 block(BLOCK_SIZE);

    const bench::Stats cpu = bench::measure_cpu(options, [&] {
      saxpy_cpu(SCALE, x.data(), y.data(), out.data(), count);
    });
    const std::vector<float> expected(out.begin(), out.begin() + count);

    // Solo el kernel: los datos ya estan en la GPU y el resultado se queda ahi.
    const bench::Stats kernel = bench::measure_gpu(options, [&] {
      launch(saxpy_kernel, grid, block, SCALE, device_x, device_y, device_out, count);
    });

    // De extremo a extremo: las dos entradas van a la GPU y el resultado vuelve.
    const bench::Stats end_to_end = bench::measure_gpu(options, [&] {
      CHECK(cudaMemcpy(device_x, x.data(), bytes, cudaMemcpyHostToDevice));
      CHECK(cudaMemcpy(device_y, y.data(), bytes, cudaMemcpyHostToDevice));
      launch(saxpy_kernel, grid, block, SCALE, device_x, device_y, device_out, count);
      CHECK(cudaMemcpy(out.data(), device_out, bytes, cudaMemcpyDeviceToHost));
    });

    // Un kernel que calcula mal tambien puede ser rapido: se comprueba en la
    // misma corrida que la GPU devolvio lo mismo que la CPU.
    float error = 0.f;
    for (int i = 0; i < count; ++i) {
      error = std::max(error, std::fabs(out[i] - expected[i]));
    }
    if (error > TOLERANCE) {
      std::fprintf(stderr, "n=%d: la GPU difiere de la CPU en %g\n", count, error);
      return 1;
    }

    report.add("cpu_seq", params, cpu);
    report.add("gpu_kernel", params, kernel);
    report.add("gpu_end_to_end", params, end_to_end);
    rows.push_back({count, cpu.median_us, kernel.median_us, end_to_end.median_us});
  }

  CHECK(cudaFree(device_x));
  CHECK(cudaFree(device_y));
  CHECK(cudaFree(device_out));

  std::printf(
      "\nmedianas en microsegundos; cpu/kernel y cpu/e2e: veces que la GPU es mas rapida\n");
  std::printf("%10s %12s %12s %14s %12s %12s\n",
              "n",
              "cpu_seq",
              "gpu_kernel",
              "gpu_end_to_end",
              "cpu/kernel",
              "cpu/e2e");
  for (const Comparison& row : rows) {
    std::printf("%10d %12.3f %12.3f %14.3f %12.2f %12.2f\n",
                row.count,
                row.cpu_us,
                row.kernel_us,
                row.end_to_end_us,
                row.cpu_us / row.kernel_us,
                row.cpu_us / row.end_to_end_us);
  }
  std::printf("\n");
  print_crossover("solo el kernel:", crossover(rows, &Comparison::kernel_us));
  print_crossover("con las copias:", crossover(rows, &Comparison::end_to_end_us));
  if (!BY_BACKEND(true, false)) {
    std::printf("aviso: esto es la emulacion en CPU; sus tiempos no dicen nada de una GPU\n");
  }
  return 0;
}
