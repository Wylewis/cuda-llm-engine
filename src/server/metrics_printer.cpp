#include "src/server/metrics_printer.h"

#include <cstdint>

namespace server {

MetricsPrinter::MetricsPrinter(const Metrics& metrics,
                               std::chrono::milliseconds period,
                               std::FILE* out)
    : metrics_(metrics), period_(period), out_(out) {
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
  const auto read = [](const std::atomic<std::int64_t>& value) {
    return static_cast<long long>(value.load(std::memory_order_relaxed));
  };
  const Clock::time_point start = Clock::now();
  Clock::time_point before = start;
  long long tokens_before = read(metrics_.tokens);
  std::unique_lock<std::mutex> lock(mutex_);
  while (!stop_changed_.wait_for(lock, period_, [this] {
    return stop_;
  })) {
    const Clock::time_point now = Clock::now();
    const long long tokens = read(metrics_.tokens);
    const double seconds = std::chrono::duration<double>(now - before).count();
    std::fprintf(out_,
                 "[%6.2f s] activas %3lld | terminadas %4lld de %4lld | pasos %6lld | "
                 "tokens %7lld | %7.0f tokens/s\n",
                 std::chrono::duration<double>(now - start).count(),
                 read(metrics_.active),
                 read(metrics_.completed),
                 read(metrics_.submitted),
                 read(metrics_.steps),
                 tokens,
                 static_cast<double>(tokens - tokens_before) / seconds);
    before = now;
    tokens_before = tokens;
  }
}

}
