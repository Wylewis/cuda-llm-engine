#include "src/server/metrics_printer.h"

#include <cstdint>

namespace server {

MetricsPrinter::MetricsPrinter(const Metrics& metrics,
                               std::chrono::milliseconds period,
                               std::FILE* out)
    : metrics_(metrics),
      period_(period),
      out_(out),
      submitted_before_(metrics.submitted),
      completed_before_(metrics.completed),
      steps_before_(metrics.steps),
      tokens_before_(metrics.tokens) {
  thread_ = std::thread([this] {
    run();
  });
}

MetricsPrinter::~MetricsPrinter() {
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  stop_changed_.notify_one();
  thread_.join();
}

void MetricsPrinter::run() {
  using Clock = std::chrono::steady_clock;
  const auto since = [](const std::atomic<std::int64_t>& value, std::int64_t before) {
    return static_cast<long long>(value.load(std::memory_order_relaxed) - before);
  };
  const Clock::time_point start = Clock::now();
  Clock::time_point before = start;
  long long tokens_last = 0;
  std::unique_lock<std::mutex> lock(mutex_);
  while (!stop_changed_.wait_for(lock, period_, [this] {
    return stop_;
  })) {
    const Clock::time_point now = Clock::now();
    const long long tokens = since(metrics_.tokens, tokens_before_);
    const double seconds = std::chrono::duration<double>(now - before).count();
    std::fprintf(out_,
                 "[%6.2f s] activas %3lld | terminadas %4lld de %4lld | pasos %6lld | "
                 "tokens %7lld | %7.0f tokens/s\n",
                 std::chrono::duration<double>(now - start).count(),
                 static_cast<long long>(metrics_.active.load(std::memory_order_relaxed)),
                 since(metrics_.completed, completed_before_),
                 since(metrics_.submitted, submitted_before_),
                 since(metrics_.steps, steps_before_),
                 tokens,
                 static_cast<double>(tokens - tokens_last) / seconds);
    before = now;
    tokens_last = tokens;
  }
}

}
