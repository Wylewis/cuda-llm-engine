// Cuanto cuesta repartir un trabajo entre los hilos del pool y desde que
// tamano conviene. Tres mediciones: un lazo que no hace nada, la GELU sobre n
// valores, que solo calcula, y la suma de un arreglo que no entra en la cache,
// que solo lee memoria.

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "bench/engine_model.h"
#include "bench/harness.h"
#include "src/engine/thread_pool.h"

namespace {

constexpr float INV_SQRT_2 = 0.70710678118654752440f;

// La GELU de un arreglo a otro: el trabajo no depende de cuantas veces se repita.
void gelu_range(const float* in, float* out, int begin, int end) {
  for (int i = begin; i < end; ++i) {
    out[i] = 0.5f * in[i] * (1.f + std::erf(in[i] * INV_SQRT_2));
  }
}

std::uint64_t sum_range(const std::uint64_t* values, std::size_t begin, std::size_t end) {
  std::uint64_t sum = 0;
  for (std::size_t i = begin; i < end; ++i) {
    sum += values[i];
  }
  return sum;
}

}

int main(int argc, char** argv) {
  const bench::Options options = bench::parse_options(argc, argv);
  const std::vector<int> thread_counts = bench::thread_counts(options);
  std::vector<std::unique_ptr<engine::ThreadPool>> pools;
  for (const int threads : thread_counts) {
    pools.push_back(std::make_unique<engine::ThreadPool>(threads));
  }

  bench::Report report("pool",
                       "cuanto cuesta repartir un trabajo entre hilos y desde que tamano conviene",
                       options,
                       bench::host_environment());

  // Un lazo con una parte por hilo que no hace nada: lo que cuesta despertar a
  // los hilos y esperar al ultimo.
  std::map<int, double> empty_us;
  for (std::size_t index = 0; index < pools.size(); ++index) {
    engine::ThreadPool& pool = *pools[index];
    const int threads = thread_counts[index];
    if (threads == 1) {
      continue;
    }
    std::atomic<int> parts{0};
    const bench::Stats stats = bench::measure_cpu(options, [&] {
      pool.parallel_for(threads, 1, [&](int, int) {
        parts.fetch_add(1, std::memory_order_relaxed);
      });
    });
    report.add("empty", "threads=" + std::to_string(threads), stats);
    empty_us[threads] = stats.median_us;
  }

  // La GELU sobre n valores, en tantas partes como hilos. Los valores van entre
  // -1 y 1, donde erf cuesta lo mismo que con las activaciones del modelo.
  const std::vector<int> sizes =
      options.quick ? std::vector<int>{256, 4096}
                    : std::vector<int>{256, 1024, 4096, 16384, 65536, 262144, 1048576};
  std::vector<float> in(static_cast<std::size_t>(sizes.back()));
  std::vector<float> out(in.size());
  std::vector<float> expected(in.size());
  std::uint32_t state = 5;
  for (float& value : in) {
    state = state * 1664525u + 1013904223u;
    value = static_cast<float>(state >> 8) / 8388608.0f - 1.0f;
  }
  gelu_range(in.data(), expected.data(), 0, sizes.back());

  // La misma cuenta con valores entre -3 y 3, en un hilo: erf tarda segun el
  // valor, y con estos toma su camino mas largo.
  {
    const int size = sizes[1];
    std::vector<float> wide(in.begin(), in.begin() + size);
    for (float& value : wide) {
      value *= 3.f;
    }
    const bench::Stats stats = bench::measure_cpu(options, [&] {
      gelu_range(wide.data(), out.data(), 0, size);
    });
    report.add("gelu_wide_values", "values=" + std::to_string(size) + " threads=1", stats);
  }

  std::map<std::pair<int, int>, double> gelu_us;
  for (const int size : sizes) {
    for (std::size_t index = 0; index < pools.size(); ++index) {
      engine::ThreadPool& pool = *pools[index];
      const int threads = thread_counts[index];
      const bench::Stats stats = bench::measure_cpu(options, [&] {
        pool.parallel_for(size, 16, [&](int begin, int end) {
          gelu_range(in.data(), out.data(), begin, end);
        });
      });
      for (int i = 0; i < size; ++i) {
        if (out[static_cast<std::size_t>(i)] != expected[static_cast<std::size_t>(i)]) {
          std::fprintf(stderr, "gelu values=%d threads=%d: resultado distinto\n", size, threads);
          return 1;
        }
      }
      report.add(
          "gelu", "values=" + std::to_string(size) + " threads=" + std::to_string(threads), stats);
      gelu_us[{size, threads}] = stats.median_us;
    }
  }

  // La suma de un arreglo que no entra en ninguna cache: cuanta memoria por
  // segundo leen los hilos entre todos.
  const std::size_t megabytes = options.quick ? 1 : 256;
  const std::size_t count = megabytes * 1024 * 1024 / sizeof(std::uint64_t);
  std::vector<std::uint64_t> big(count);
  for (std::size_t i = 0; i < count; ++i) {
    big[i] = i * 2654435761u;
  }
  const std::uint64_t expected_sum = sum_range(big.data(), 0, count);
  // Las partes se cuentan en bloques de 4096 valores para que el lazo entre en un int.
  constexpr std::size_t BLOCK = 4096;
  const int blocks = static_cast<int>(count / BLOCK);
  std::map<int, double> read_us;
  for (std::size_t index = 0; index < pools.size(); ++index) {
    engine::ThreadPool& pool = *pools[index];
    const int threads = thread_counts[index];
    std::atomic<std::uint64_t> total{0};
    const bench::Stats stats = bench::measure_cpu(options, [&] {
      total.store(0);
      pool.parallel_for(blocks, 1, [&](int begin, int end) {
        total.fetch_add(sum_range(big.data(), begin * BLOCK, end * BLOCK));
      });
    });
    if (total.load() != expected_sum) {
      std::fprintf(stderr, "memory_read threads=%d: suma distinta\n", threads);
      return 1;
    }
    report.add("memory_read",
               "megabytes=" + std::to_string(megabytes) + " threads=" + std::to_string(threads),
               stats);
    read_us[threads] = stats.median_us;
  }

  std::printf("\nrepartir un lazo vacio, medianas\n%8s %12s\n", "hilos", "us");
  for (const auto& [threads, us] : empty_us) {
    std::printf("%8d %12.2f\n", threads, us);
  }

  std::printf("\nla GELU: veces mas rapida que con un hilo\n%10s %12s", "valores", "1 hilo, us");
  for (const int threads : thread_counts) {
    if (threads > 1) {
      std::printf(" %9d", threads);
    }
  }
  std::printf("\n");
  for (const int size : sizes) {
    const double one = gelu_us.at({size, 1});
    std::printf("%10d %12.2f", size, one);
    for (const int threads : thread_counts) {
      if (threads > 1) {
        std::printf(" %9.2f", one / gelu_us.at({size, threads}));
      }
    }
    std::printf("\n");
  }

  std::printf("\nleer %zu MB\n%8s %12s %12s\n", megabytes, "hilos", "ms", "GB/s");
  for (const auto& [threads, us] : read_us) {
    std::printf("%8d %12.2f %12.1f\n",
                threads,
                us / 1e3,
                static_cast<double>(megabytes) * 1024 * 1024 / 1e9 / (us / 1e6));
  }
  return 0;
}
