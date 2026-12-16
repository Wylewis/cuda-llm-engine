#pragma once

// El servidor. Muchos hilos cliente piden continuar un texto y reciben enseguida
// un future; un solo hilo, el planificador, es dueno del modelo. En cada vuelta
// deja entrar a las peticiones que quepan, hace un paso de decode para todas
// las activas y entrega las que terminaron. Las peticiones entran y salen entre
// un paso y otro, sin esperar a que termine el lote entero.

#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <future>
#include <string>
#include <thread>
#include <vector>

#include "src/server/backend.h"
#include "src/server/request_queue.h"
#include "src/tokenizer/bpe.h"

namespace server {

struct Request {
  std::string prompt;
  int max_tokens = 100;
  Sampling sampling;
  std::uint64_t seed = 0;
};

enum class Finish {
  EndOfText,    // el modelo cerro el texto
  TokenLimit,   // llego a max_tokens
  ContextFull,  // la secuencia lleno el contexto
};

struct Completion {
  std::string text;  // solo lo generado
  int prompt_tokens = 0;
  int tokens = 0;
  Finish finish = Finish::TokenLimit;
  // Desde que se llamo a submit: hasta que salio de la cola, hasta el primer
  // token y hasta el final.
  double queue_ms = 0.0;
  double first_token_ms = 0.0;
  double total_ms = 0.0;
};

// Lo que lleva contado el servidor. Las actualiza el planificador y las puede
// leer cualquier hilo mientras cambian: cada una es un atomico por separado, y
// una lectura de varias no es una foto de un mismo instante.
struct Metrics {
  std::atomic<std::int64_t> submitted{0};
  std::atomic<std::int64_t> completed{0};
  std::atomic<std::int64_t> failed{0};
  std::atomic<std::int64_t> tokens{0};
  std::atomic<std::int64_t> steps{0};
  std::atomic<std::int64_t> step_entries{0};  // sumando las activas de cada paso
  std::atomic<std::int64_t> active{0};
};

class Server {
 public:
  // Arranca el hilo del planificador, que crea el modelo con `slots` lugares.
  // `tokenizer` tiene que vivir mas que el servidor. Lanza
  // std::invalid_argument si slots < 1; si el modelo no se puede crear, todas
  // las peticiones reciben ese error.
  Server(BackendFactory factory, const bpe::Tokenizer& tokenizer, int slots);

  // Como close().
  ~Server();

  Server(const Server&) = delete;
  Server& operator=(const Server&) = delete;

  // Encola una peticion y vuelve enseguida. La puede llamar cualquier hilo. El
  // prompt se pasa a tokens en el hilo que llama, para no ocupar al
  // planificador. Si la peticion no es valida o el servidor ya se cerro, el
  // future entrega la excepcion.
  std::future<Completion> submit(Request request);

  // Deja de aceptar peticiones, termina las que hay y espera al planificador.
  // La llama un solo hilo.
  void close();

  const Metrics& metrics() const {
    return metrics_;
  }

 private:
  using Clock = std::chrono::steady_clock;

  struct Pending {
    Request request;
    std::vector<Token> prompt;
    std::promise<Completion> promise;
    Clock::time_point submitted;
  };

  // Una peticion que ya entro al lote.
  struct Active {
    Pending pending;
    int slot = 0;
    std::vector<Token> generated;
    Completion completion;
    bool done = false;
  };

  void run();
  // Hace el prefill de las que llegan, cada una en un lugar libre.
  void admit(Backend& backend, std::vector<Pending> arrivals);
  void decode(Backend& backend);
  // Agrega el token que salio y mira si con el la peticion termina.
  void accept(Active& active, Token token, int context);
  // Entrega las terminadas y libera sus lugares.
  void retire();
  void fail(std::promise<Completion>& promise, std::exception_ptr error);

  const BackendFactory factory_;
  const bpe::Tokenizer& tokenizer_;
  const int slots_;
  RequestQueue<Pending> queue_;
  Metrics metrics_;
  // Solo los toca el hilo del planificador.
  std::vector<Active> active_;
  std::vector<int> free_slots_;
  std::thread scheduler_;  // el ultimo: arranca cuando lo demas ya esta listo
};

}
