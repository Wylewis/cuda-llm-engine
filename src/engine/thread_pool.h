#pragma once

// Un grupo fijo de hilos que se reparten un lazo. Los hilos se crean una sola
// vez. Para cada lazo se despierta, con una condition_variable por hilo, solo a
// los que tienen una parte, y quien llama espera con otra a que terminen
// todos: nadie espera dando vueltas.

#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

namespace engine {

class ThreadPool {
 public:
  // `threads` cuenta al hilo que llama, que hace una de las partes: se crean
  // threads - 1 hilos. Lanza std::invalid_argument si threads < 1.
  explicit ThreadPool(int threads);
  ~ThreadPool();
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  int threads() const {
    return static_cast<int>(workers_.size()) + 1;
  }

  // En cuantas partes reparte parallel_for un lazo de `count` elementos: a lo
  // sumo una por hilo, y cada una con `grain` elementos o mas.
  int parts(int count, int grain) const;

  // Llama a body(begin, end) con partes contiguas que cubren [0, count) una
  // sola vez, cada una en un hilo distinto, y vuelve cuando todas terminaron.
  // Los limites entre partes son multiplos de `grain`. Si hay una sola parte,
  // la hace el hilo que llama sin despertar a nadie.
  //
  // `body` no puede lanzar excepciones ni llamar a parallel_for. Si varios
  // hilos llaman a la vez, sus lazos se hacen uno despues del otro.
  template <class Body>
  void parallel_for(int count, int grain, Body&& body) {
    using Stored = std::remove_reference_t<Body>;
    // Un puntero a funcion y un puntero al cuerpo, en vez de std::function:
    // repartir un lazo no pide memoria.
    run(
        count,
        grain,
        [](const void* context, int begin, int end) {
          (*static_cast<const Stored*>(context))(begin, end);
        },
        &body);
  }

 private:
  using Invoke = void (*)(const void* context, int begin, int end);

  struct Loop {
    int count = 0;
    int grain = 1;
    int parts = 0;
    Invoke invoke = nullptr;
    const void* context = nullptr;
  };

  struct Worker {
    std::thread thread;
    std::condition_variable wake;
    // Tiene una parte del lazo actual sin empezar. Lo protege mutex_.
    bool has_work = false;
  };

  void run(int count, int grain, Invoke invoke, const void* context);
  // El hilo `index` hace siempre la parte index + 1; la parte 0 es de quien llama.
  void work(int index);
  static void run_part(const Loop& loop, int part);

  std::vector<std::unique_ptr<Worker>> workers_;
  // Solo un lazo a la vez usa a los hilos.
  std::mutex loop_mutex_;
  // Protege todo lo que sigue.
  std::mutex mutex_;
  std::condition_variable done_;
  Loop loop_;
  // Partes del lazo actual que todavia no terminaron, sin contar la de quien llama.
  int pending_ = 0;
  bool stop_ = false;
};

}
