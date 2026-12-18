#pragma once

// Escribe cada cierto tiempo lo que conto un servidor desde que esto se creo:
// lo de antes, como una peticion para cargar el modelo, no se informa. Duerme
// con una espera con limite de tiempo: al destruirlo se despierta enseguida, sin
// aguardar a que se cumpla el periodo.

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <thread>

#include "src/server/server.h"

namespace server {

class MetricsPrinter {
 public:
  // `metrics` y `out` tienen que vivir mas que esto.
  MetricsPrinter(const Metrics& metrics, std::chrono::milliseconds period, std::FILE* out);
  ~MetricsPrinter();

  MetricsPrinter(const MetricsPrinter&) = delete;
  MetricsPrinter& operator=(const MetricsPrinter&) = delete;

 private:
  void run();

  const Metrics& metrics_;
  const std::chrono::milliseconds period_;
  std::FILE* const out_;
  // Lo que el servidor ya habia contado al crear esto.
  const std::int64_t submitted_before_;
  const std::int64_t completed_before_;
  const std::int64_t steps_before_;
  const std::int64_t tokens_before_;
  std::mutex mutex_;
  std::condition_variable stop_changed_;
  bool stop_ = false;
  std::thread thread_;
};

}
