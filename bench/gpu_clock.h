#pragma once

// Reloj y entorno de GPU para el arnes. Con nvcc mide con eventos CUDA, como
// pide el enunciado. La emulacion no tiene eventos y sus lanzamientos son
// sincronos, asi que ahi se usa el reloj de CPU.

#include <cstdio>
#include <string>

#include "cuda_compat.h"
#include "bench/harness.h"

namespace bench {

template <class Operation>
Stats measure_gpu(const Options& options, Operation&& operation) {
#ifdef __CUDACC__
  cudaEvent_t start;
  cudaEvent_t stop;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&stop));
  const Stats stats = measure(options, [&](long iterations) {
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
