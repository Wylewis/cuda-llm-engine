#include "src/engine/thread_pool.h"

#include <algorithm>
#include <stdexcept>

namespace engine {

ThreadPool::ThreadPool(int threads) {
  if (threads < 1) {
    throw std::invalid_argument("el pool necesita al menos un hilo");
  }
  // Primero todos los Worker y despues sus hilos: un hilo ya en marcha no
  // puede encontrar la lista a medio armar.
  for (int index = 0; index + 1 < threads; ++index) {
    workers_.push_back(std::make_unique<Worker>());
  }
  for (int index = 0; index + 1 < threads; ++index) {
    workers_[static_cast<std::size_t>(index)]->thread = std::thread([this, index] {
      work(index);
    });
  }
}

ThreadPool::~ThreadPool() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  for (const std::unique_ptr<Worker>& worker : workers_) {
    worker->wake.notify_one();
  }
  for (const std::unique_ptr<Worker>& worker : workers_) {
    worker->thread.join();
  }
}

int ThreadPool::parts(int count, int grain) const {
  return std::max(1, std::min(threads(), count / std::max(1, grain)));
}

void ThreadPool::run_part(const Loop& loop, int part) {
  // Los limites se cuentan en granos enteros; lo que sobra queda en la ultima parte.
  const long grains = loop.count / loop.grain;
  const int begin = static_cast<int>(grains * part / loop.parts) * loop.grain;
  const int end = part + 1 == loop.parts
                      ? loop.count
                      : static_cast<int>(grains * (part + 1) / loop.parts) * loop.grain;
  loop.invoke(loop.context, begin, end);
}

void ThreadPool::run(int count, int grain, Invoke invoke, const void* context) {
  if (count <= 0) {
    return;
  }
  Loop loop;
  loop.count = count;
  loop.grain = std::max(1, grain);
  loop.parts = parts(count, grain);
  loop.invoke = invoke;
  loop.context = context;
  if (loop.parts == 1) {
    invoke(context, 0, count);
    return;
  }

  std::lock_guard<std::mutex> one_loop(loop_mutex_);
  {
    std::lock_guard<std::mutex> lock(mutex_);
    loop_ = loop;
    pending_ = loop.parts - 1;
    for (int part = 1; part < loop.parts; ++part) {
      workers_[static_cast<std::size_t>(part - 1)]->has_work = true;
    }
  }
  // Solo se despierta a los hilos que tienen una parte.
  for (int part = 1; part < loop.parts; ++part) {
    workers_[static_cast<std::size_t>(part - 1)]->wake.notify_one();
  }
  run_part(loop, 0);
  std::unique_lock<std::mutex> lock(mutex_);
  done_.wait(lock, [this] {
    return pending_ == 0;
  });
}

void ThreadPool::work(int index) {
  Worker& self = *workers_[static_cast<std::size_t>(index)];
  std::unique_lock<std::mutex> lock(mutex_);
  for (;;) {
    self.wake.wait(lock, [&] {
      return stop_ || self.has_work;
    });
    if (stop_) {
      return;
    }
    self.has_work = false;
    const Loop loop = loop_;
    lock.unlock();
    run_part(loop, index + 1);
    lock.lock();
    if (--pending_ == 0) {
      done_.notify_one();
    }
  }
}

}
