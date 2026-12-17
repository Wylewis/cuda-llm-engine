#pragma once

// Reloj y entorno de GPU para el arnes. Con nvcc mide con eventos CUDA, como
// pide el enunciado. Antes de medir hace trabajar a la tarjeta gpu_ramp_us, y
// cada corrida dura gpu_min_batch_us, mas que en CPU: asi se mide con el reloj
// de la tarjeta al maximo y no con el que le dejo el reposo anterior. Y antes de
// eso espera a que este fria, porque con calor tambien lo baja. La emulacion no
// tiene eventos y sus lanzamientos son sincronos, asi que ahi se usa el reloj de
// CPU sin cambios.

#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>

#include "cuda_compat.h"
#include "bench/harness.h"

namespace bench {

#ifdef __CUDACC__
// Un dato de la tarjeta que no esta en la API de CUDA. Vacio si no se puede leer.
inline std::string nvidia_smi(const std::string& field) {
  const std::string command =
      "nvidia-smi --query-gpu=" + field + " --format=csv,noheader,nounits 2>/dev/null";
  char line[128] = {};
  FILE* pipe = popen(command.c_str(), "r");
  if (pipe != nullptr) {
    if (std::fgets(line, sizeof line, pipe) == nullptr) {
      line[0] = '\0';
    }
    pclose(pipe);
  }
  std::string value = line;
  value.erase(value.find_last_not_of(" \r\n") + 1);
  return value;
}

// Espera a que la tarjeta se enfrie. Desde unos 85 grados baja su reloj para
// protegerse: tras un minuto de trabajo seguido, el mismo prefill tardo 30 %
// mas (entrada 22 de docs/bitacora.md). Si no baja en dos minutos, sigue.
inline void cool_gpu(const Options& options) {
  constexpr int COOL_CELSIUS = 65;
  constexpr int MAX_SECONDS = 120;
  for (int waited = 0; !options.quick && waited < MAX_SECONDS; waited += 2) {
    if (std::atoi(nvidia_smi("temperature.gpu").c_str()) <= COOL_CELSIUS) {
      return;
    }
    std::this_thread::sleep_for(std::chrono::seconds(2));
  }
}

// Entre dos corridas que duran segundos: la deja enfriar y le vuelve a subir el
// reloj, que en la espera bajo. Lo sube escribiendo memoria, porque repetir la
// operacion medida la calentaria otra vez.
inline void rest_gpu(const Options& options) {
  constexpr std::size_t BYTES = 64u << 20;
  cool_gpu(options);
  void* memory = nullptr;
  CHECK(cudaMalloc(&memory, BYTES));
  const auto start = std::chrono::steady_clock::now();
  while (
      std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() <
      options.gpu_ramp_us) {
    CHECK(cudaMemset(memory, 0, BYTES));
    CHECK(cudaDeviceSynchronize());
  }
  CHECK(cudaFree(memory));
}
#endif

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
    for (int i = 0; i < RAMP_BURST && ramp_us() < options.gpu_ramp_us; ++i) {
      operation();
    }
    CHECK(cudaDeviceSynchronize());
  }
}

template <class Operation>
Stats measure_gpu(const Options& options, Operation&& operation) {
#ifdef __CUDACC__
  // Una corrida que dura varios segundos la calienta sola: se enfria entre una
  // y otra.
  constexpr float LONG_RUN_MS = 2000.f;
  cool_gpu(options);
  ramp_gpu(options, operation);
  cudaEvent_t start;
  cudaEvent_t stop;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&stop));
  Options sustained = options;
  sustained.min_batch_us = options.gpu_min_batch_us;
  float elapsed_ms = 0.f;
  const Stats stats = measure(sustained, [&](long iterations) {
    if (elapsed_ms > LONG_RUN_MS) {
      rest_gpu(options);
    }
    CHECK(cudaEventRecord(start));
    for (long i = 0; i < iterations; ++i) {
      operation();
    }
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    // Un lanzamiento que falla no hace trabajo: sin esto saldria como el mas rapido.
    CHECK(cudaGetLastError());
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

inline Environment gpu_environment() {
  Environment environment = host_environment();
  environment.backend = CUDA_BACKEND;
  int device = 0;
#ifdef __CUDACC__
  CHECK(cudaGetDevice(&device));
  int runtime = 0;
  CHECK(cudaRuntimeGetVersion(&runtime));
  environment.cuda = std::to_string(runtime / 1000) + "." + std::to_string(runtime % 1000 / 10);
  const std::string driver = nvidia_smi("driver_version");
  environment.driver = driver.empty() ? "desconocido" : driver;
  environment.compiler += " + nvcc " + std::to_string(__CUDACC_VER_MAJOR__) + "." +
                          std::to_string(__CUDACC_VER_MINOR__);
#endif
  cudaDeviceProp properties;
  CHECK(cudaGetDeviceProperties(&properties, device));
  environment.device = properties.name;
  return environment;
}

}
