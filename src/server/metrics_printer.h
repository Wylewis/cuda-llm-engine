#pragma once

// Escribe cada cierto tiempo lo que lleva contado un servidor. Duerme con una
// espera con limite de tiempo: al destruirlo se despierta enseguida, sin
// aguardar a que se cumpla el periodo.

#include <chrono>
#include <condition_variable>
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
  std::mutex mutex_;
  std::condition_variable stop_changed_;
  bool stop_ = false;
  std::thread thread_;
};

}
