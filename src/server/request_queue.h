#pragma once

// La cola entre los clientes y el hilo del servidor: un deque detras de un
// mutex. Muchos hilos agregan y uno solo saca.

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>
#include <utility>
#include <vector>

namespace server {

template <class Item>
class RequestQueue {
 public:
  // Falso si la cola ya se cerro: entonces `item` queda como estaba.
  bool push(Item&& item) {
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      if (closed_) {
        return false;
      }
      items_.push_back(std::move(item));
    }
    not_empty_.notify_one();
    return true;
  }

  // Saca hasta `limit`, en el orden en que llegaron. Con `wait`, si no hay nada
  // duerme hasta que llegue algo o se cierre la cola; sin `wait` vuelve con lo
  // que haya. Vacio con `wait` quiere decir que se cerro y no queda nada.
  std::vector<Item> take(std::size_t limit, bool wait) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (wait) {
      not_empty_.wait(lock, [this] {
        return !items_.empty() || closed_;
      });
    }
    std::vector<Item> taken;
    while (taken.size() < limit && !items_.empty()) {
      taken.push_back(std::move(items_.front()));
      items_.pop_front();
    }
    return taken;
  }

  // No entra nada mas; lo que ya estaba se puede seguir sacando.
  void close() {
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      closed_ = true;
    }
    not_empty_.notify_all();
  }

 private:
  std::mutex mutex_;
  std::condition_variable not_empty_;
  std::deque<Item> items_;
  bool closed_ = false;
};

}
