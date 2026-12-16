#pragma once

// Reloj y entorno de GPU para el arnes. Con nvcc mide con eventos CUDA, como
// pide el enunciado. Antes de medir hace trabajar a la tarjeta gpu_ramp_us, y
// cada corrida dura gpu_min_batch_us, mas que en CPU: asi se mide con el reloj
// de la tarjeta al maximo y no con el que le dejo el reposo anterior. La
// emulacion no tiene eventos y sus lanzamientos son sincronos, asi que ahi se
// usa el reloj de CPU sin cambios.

#include <chrono>
#include <cstdio>
#include <string>

#include "cuda_compat.h"
#include "bench/harness.h"

namespace bench {

// Hace trabajar a la tarjeta gpu_ramp_us para que suba su reloj.
template <class Operation>
void ramp_gpu(const Options& options, Operation&& operation) {
  // De a varios lanzamientos seguidos: si se esperara tras cada uno, la
  // tarjeta veria ratos sin trabajo y no llegaria a su reloj maximo.
  constexpr int RAMP_BURST = 4;
  const auto ramp_start = std::chrono::steady_clock::now();
  const auto ramp_us = [&] {
    const auto elapsed = std::chrono::steady_clock::now() - ramp_start;
    return std::chrono::duration<double, std::micro>(elapsed).count();
  };
  while (ramp_us() < options.gpu_ramp_us) {
    for (int i = 0; i < RAMP_BURST; ++i) {
      operation();
    }
    CHECK(cudaDeviceSynchronize());
  }
}

template <class Operation>
Stats measure_gpu(const Options& options, Operation&& operation) {
#ifdef __CUDACC__
  ramp_gpu(options, operation);
  cudaEvent_t start;
  cudaEvent_t stop;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&stop));
  Options sustained = options;
  sustained.min_batch_us = options.gpu_min_batch_us;
  const Stats stats = measure(sustained, [&](long iterations) {
    CHECK(cudaEventRecord(start));
    for (long i = 0; i < iterations; ++i) {
      operation();
    }
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    // Un lanzamiento que falla no hace trabajo: sin esto saldria como el mas rapido.
    CHECK(cudaGetLastError());
    float elapsed_ms = 0.f;
    CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
    return 1000.0 * static_cast<double>(elapsed_ms);
  });
  CHECK(cudaEventDestroy(start));
  CHECK(cudaEventDestroy(stop));
  return stats;
#else
  const Stats stats = measure_cpu(options, operation);
  CHECK(cudaGetLastError());
  return stats;
#endif
}

#ifdef __CUDACC__
// La version del driver no esta en la API de CUDA; nvidia-smi la conoce.
inline std::string driver_version() {
  char line[128] = {};
  const char* command = "nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null";
  FILE* pipe = popen(command, "r");
  if (pipe != nullptr) {
    if (std::fgets(line, sizeof line, pipe) == nullptr) {
      line[0] = '\0';
    }
    pclose(pipe);
  }
  std::string version = line;
  version.erase(version.find_last_not_of(" \r\n") + 1);
  return version.empty() ? "desconocido" : version;
}
#endif

inline Environment gpu_environment() {
  Environment environment = host_environment();
  environment.backend = CUDA_BACKEND;
  int device = 0;
#ifdef __CUDACC__
  CHECK(cudaGetDevice(&device));
  int runtime = 0;
  CHECK(cudaRuntimeGetVersion(&runtime));
  environment.cuda = std::to_string(runtime / 1000) + "." + std::to_string(runtime % 1000 / 10);
  environment.driver = driver_version();
  environment.compiler += " + nvcc " + std::to_string(__CUDACC_VER_MAJOR__) + "." +
                          std::to_string(__CUDACC_VER_MINOR__);
#endif
  cudaDeviceProp properties;
  CHECK(cudaGetDeviceProperties(&properties, device));
  environment.device = properties.name;
  return environment;
}

}
