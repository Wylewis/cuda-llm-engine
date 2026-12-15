// El pool de hilos: que reparte cada lazo entero y una sola vez, que respeta
// el grano, y que no pierde trabajo cuando se lo usa muchas veces seguidas o
// desde varios hilos a la vez.

#include <atomic>
#include <cstddef>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "expect.h"
#include "src/engine/thread_pool.h"

namespace {

using engine::ThreadPool;

void test_rejects_a_pool_without_threads() {
  bool thrown = false;
  try {
    ThreadPool pool(0);
  } catch (const std::invalid_argument&) {
    thrown = true;
  }
  EXPECT_TRUE(thrown);
}

void test_parts() {
  ThreadPool pool(4);
  EXPECT_TRUE(pool.threads() == 4);
  EXPECT_TRUE(pool.parts(100, 1) == 4);
  EXPECT_TRUE(pool.parts(3, 1) == 3);
  EXPECT_TRUE(pool.parts(100, 30) == 3);
  EXPECT_TRUE(pool.parts(100, 50) == 2);
  // Menos de dos granos: una sola parte.
  EXPECT_TRUE(pool.parts(99, 50) == 1);
  EXPECT_TRUE(pool.parts(5, 100) == 1);
  EXPECT_TRUE(pool.parts(0, 1) == 1);
  // Un grano que no es positivo vale como 1.
  EXPECT_TRUE(pool.parts(100, 0) == 4);
}

void test_covers_every_element_once() {
  for (const int threads : {1, 2, 3, 4, 8}) {
    ThreadPool pool(threads);
    for (const int count : {0, 1, 2, 5, 16, 17, 100, 1000}) {
      for (const int grain : {1, 3, 4, 16, 64}) {
        std::vector<std::atomic<int>> hits(static_cast<std::size_t>(count));
        for (std::atomic<int>& hit : hits) {
          hit.store(0);
        }
        std::mutex mutex;
        std::vector<std::pair<int, int>> chunks;
        pool.parallel_for(count, grain, [&](int begin, int end) {
          for (int i = begin; i < end; ++i) {
            hits[static_cast<std::size_t>(i)].fetch_add(1);
          }
          std::lock_guard<std::mutex> lock(mutex);
          chunks.emplace_back(begin, end);
        });

        bool once = true;
        for (const std::atomic<int>& hit : hits) {
          once = once && hit.load() == 1;
        }
        EXPECT_TRUE(once);
        if (count == 0) {
          EXPECT_TRUE(chunks.empty());
          continue;
        }
        EXPECT_TRUE(static_cast<int>(chunks.size()) == pool.parts(count, grain));
        for (const auto& [begin, end] : chunks) {
          EXPECT_TRUE(begin < end);
          // Ninguna parte queda con menos de un grano, salvo que sea la unica.
          EXPECT_TRUE(end - begin >= grain || chunks.size() == 1);
          EXPECT_TRUE(begin % grain == 0);
          EXPECT_TRUE(end % grain == 0 || end == count);
        }
      }
    }
  }
}

void test_one_part_runs_on_the_caller() {
  ThreadPool pool(4);
  std::thread::id ran_on;
  int calls = 0;
  pool.parallel_for(7, 4, [&](int begin, int end) {
    ran_on = std::this_thread::get_id();
    calls += end - begin;
  });
  EXPECT_TRUE(ran_on == std::this_thread::get_id());
  EXPECT_TRUE(calls == 7);
}

void test_each_part_runs_on_its_own_thread() {
  ThreadPool pool(4);
  std::mutex mutex;
  std::set<std::thread::id> ids;
  bool caller_took_the_first = false;
  pool.parallel_for(4, 1, [&](int begin, int) {
    std::lock_guard<std::mutex> lock(mutex);
    ids.insert(std::this_thread::get_id());
    if (begin == 0) {
      caller_took_the_first = true;
    }
  });
  EXPECT_TRUE(ids.size() == 4);
  EXPECT_TRUE(ids.count(std::this_thread::get_id()) == 1);
  EXPECT_TRUE(caller_took_the_first);
}

void test_many_loops_in_a_row() {
  // Cada lazo tiene que despertar a los hilos de nuevo y esperar a todos: si
  // uno se quedara con el lazo anterior o se perdiera un aviso, la suma no da.
  ThreadPool pool(4);
  long total = 0;
  for (int loop = 0; loop < 3000; ++loop) {
    const int count = 4 + loop % 13;
    std::atomic<long> sum{0};
    pool.parallel_for(count, 1, [&](int begin, int end) {
      long local = 0;
      for (int i = begin; i < end; ++i) {
        local += i + 1;
      }
      sum.fetch_add(local);
    });
    EXPECT_TRUE(sum.load() == static_cast<long>(count) * (count + 1) / 2);
    total += sum.load();
  }
  EXPECT_TRUE(total > 0);
}

void test_loops_with_fewer_parts_than_threads() {
  // Lazos que no dan trabajo a todos los hilos, mezclados con otros que si.
  ThreadPool pool(8);
  for (int loop = 0; loop < 500; ++loop) {
    const int count = 1 + loop % 9;
    std::atomic<int> covered{0};
    pool.parallel_for(count, 1, [&](int begin, int end) {
      covered.fetch_add(end - begin);
    });
    EXPECT_TRUE(covered.load() == count);
  }
}

void test_callers_from_several_threads() {
  ThreadPool pool(4);
  std::vector<std::thread> callers;
  std::atomic<int> wrong{0};
  for (int caller = 0; caller < 4; ++caller) {
    callers.emplace_back([&pool, &wrong, caller] {
      for (int loop = 0; loop < 300; ++loop) {
        const int count = 8 + caller;
        std::atomic<int> covered{0};
        pool.parallel_for(count, 1, [&](int begin, int end) {
          covered.fetch_add(end - begin);
        });
        if (covered.load() != count) {
          wrong.fetch_add(1);
        }
      }
    });
  }
  for (std::thread& caller : callers) {
    caller.join();
  }
  EXPECT_TRUE(wrong.load() == 0);
}

void test_destroying_a_pool() {
  // Con y sin haber repartido nada antes: el destructor no puede quedarse
  // esperando a un hilo dormido.
  for (int round = 0; round < 50; ++round) {
    ThreadPool idle(3);
    ThreadPool used(3);
    std::atomic<int> covered{0};
    used.parallel_for(3, 1, [&](int begin, int end) {
      covered.fetch_add(end - begin);
    });
    EXPECT_TRUE(covered.load() == 3);
  }
}

}

int main() {
  test_rejects_a_pool_without_threads();
  test_parts();
  test_covers_every_element_once();
  test_one_part_runs_on_the_caller();
  test_each_part_runs_on_its_own_thread();
  test_many_loops_in_a_row();
  test_loops_with_fewer_parts_than_threads();
  test_callers_from_several_threads();
  test_destroying_a_pool();
  return test::finish("thread_pool_test");
}
