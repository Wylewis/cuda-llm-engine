// Cuanto agrega el servidor, sin el modelo: un contador compartido con atomicos
// y con un mutex, una peticion que va y vuelve por la cola, y la vuelta del
// planificador, con un modelo que contesta al instante.

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "bench/harness.h"
#include "src/server/server.h"

namespace {

using Clock = std::chrono::steady_clock;

double microseconds_since(Clock::time_point start) {
  return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

// `threads` hilos hacen update(hilo) tantas veces cada uno. El tiempo corre
// desde que estan todos listos hasta que termina el ultimo.
template <class Update>
double time_updates(int threads, long updates, const Update& update) {
  std::atomic<int> ready{0};
  std::atomic<bool> go{false};
  std::vector<std::thread> workers;
  for (int t = 0; t < threads; ++t) {
    workers.emplace_back([&, t] {
      ready.fetch_add(1);
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      for (long i = 0; i < updates; ++i) {
        update(t);
      }
    });
  }
  while (ready.load() < threads) {
    std::this_thread::yield();
  }
  const Clock::time_point start = Clock::now();
  go.store(true, std::memory_order_release);
  for (std::thread& worker : workers) {
    worker.join();
  }
  return microseconds_since(start);
}

// Cada uno en su linea de cache.
struct alignas(64) PaddedCounter {
  std::atomic<std::int64_t> value{0};
};

// No calcula nada: cada peticion genera siempre el mismo token, o ninguno.
class NullBackend : public server::Backend {
 public:
  explicit NullBackend(bool answers) : token_(answers ? 'a' : bpe::END_OF_TEXT) {
  }

  int context() const override {
    return 1 << 20;
  }

  server::Token start(int,
                      const std::vector<server::Token>&,
                      const server::Sampling&,
                      float) override {
    return token_;
  }

  std::vector<server::Token> step(const std::vector<server::Step>& steps) override {
    return std::vector<server::Token>(steps.size(), token_);
  }

 private:
  const server::Token token_;
};

server::BackendFactory null_backend(bool answers) {
  return [answers](int) {
    return std::make_unique<NullBackend>(answers);
  };
}

// De los tiempos de una operacion que hace `steps` pasos a los de uno solo.
bench::Stats per_step(bench::Stats stats, int steps) {
  for (double* const us :
       {&stats.min_us, &stats.q1_us, &stats.median_us, &stats.q3_us, &stats.max_us}) {
    *us /= steps;
  }
  return stats;
}

// Manda `count` peticiones juntas y espera todas.
void round_trip(server::Server& server, int count, int tokens) {
  std::vector<std::future<server::Completion>> futures;
  for (int i = 0; i < count; ++i) {
    server::Request request;
    request.prompt = "a";
    request.max_tokens = tokens;
    futures.push_back(server.submit(std::move(request)));
  }
  for (std::future<server::Completion>& future : futures) {
    future.wait();
  }
}

}

int main(int argc, char** argv) {
  const bench::Options options = bench::parse_options(argc, argv);
  bench::Report report("server_overhead",
                       "cuanto agrega el servidor, sin contar el modelo",
                       options,
                       bench::host_environment());

  const std::vector<int> thread_counts =
      options.quick ? std::vector<int>{1, 2} : std::vector<int>{1, 2, 4, 8, 16};
  const char* const counters[] = {"count_atomic", "count_mutex", "count_per_thread"};
  std::map<std::pair<std::string, int>, double> count_us;
  for (const int threads : thread_counts) {
    std::atomic<std::int64_t> shared{0};
    std::mutex mutex;
    std::int64_t guarded = 0;
    std::vector<PaddedCounter> own(static_cast<std::size_t>(threads));
    const auto add = [&](const char* name, const auto& update) {
      long expected = 0;
      const bench::Stats stats = bench::measure(options, [&](long updates) {
        expected += updates * threads;
        return time_updates(threads, updates, update);
      });
      report.add(name, "threads=" + std::to_string(threads), stats);
      count_us[{name, threads}] = stats.median_us;
      return expected;
    };
    bool right = add(counters[0], [&](int) {
                   shared.fetch_add(1, std::memory_order_relaxed);
                 }) == shared.load();
    right = add(counters[1],
                [&](int) {
                  const std::lock_guard<std::mutex> lock(mutex);
                  ++guarded;
                }) == guarded &&
            right;
    // Solo su hilo lo escribe: alcanza con leer y guardar, sin bloquear la linea.
    const long expected = add(counters[2], [&](int t) {
      std::atomic<std::int64_t>& value = own[static_cast<std::size_t>(t)].value;
      value.store(value.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
    });
    std::int64_t total = 0;
    for (const PaddedCounter& counter : own) {
      total += counter.value.load();
    }
    if (!right || total != expected) {
      std::fprintf(stderr, "threads=%d: se perdieron sumas\n", threads);
      return 1;
    }
  }

  const bpe::Tokenizer tokenizer(std::vector<bpe::Merge>{});
  const std::vector<int> sizes =
      options.quick ? std::vector<int>{1, 4} : std::vector<int>{1, 4, 16, 64};
  std::map<int, double> request_us;
  std::map<int, double> step_us;
  for (const int size : sizes) {
    server::Server server(null_backend(false), tokenizer, size);
    const bench::Stats stats = bench::measure_cpu(options, [&] {
      round_trip(server, size, 1);
    });
    report.add("request", "requests=" + std::to_string(size), stats);
    request_us[size] = stats.median_us / size;
  }
  for (const int size : sizes) {
    // Las peticiones son largas para que entrar y salir casi no cuente.
    const int tokens = options.quick ? 20 : 2000;
    server::Server server(null_backend(true), tokenizer, size);
    const bench::Stats stats = per_step(bench::measure_cpu(options,
                                                           [&] {
                                                             round_trip(server, size, tokens);
                                                           }),
                                        tokens);
    report.add("step", "active=" + std::to_string(size), stats);
    step_us[size] = stats.median_us;
  }

  std::printf(
      "\nnanosegundos por suma, medianas, contando las de todos los hilos\n"
      "%8s %12s %12s %12s\n",
      "hilos",
      "atomico",
      "mutex",
      "uno por hilo");
  for (const int threads : thread_counts) {
    std::printf("%8d", threads);
    for (const char* const counter : counters) {
      std::printf(" %12.2f", 1e3 * count_us.at({counter, threads}) / threads);
    }
    std::printf("\n");
  }
  std::printf("\nel servidor con un modelo que no tarda nada, medianas\n%12s %16s %16s\n",
              "peticiones",
              "ida y vuelta, us",
              "paso, us");
  for (const int size : sizes) {
    std::printf("%12d %16.2f %16.3f\n", size, request_us.at(size), step_us.at(size));
  }
  return 0;
}
