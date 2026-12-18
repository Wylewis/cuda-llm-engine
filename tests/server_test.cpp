// El servidor, con un modelo de mentira que controla la prueba: que cada
// peticion se conteste una sola vez y con lo suyo aunque comparta el lote, que
// entren y salgan entre pasos, y que los errores lleguen a quien corresponde.
// Al final, el motor de CPU de verdad contra el mismo bucle sin servidor.

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "expect.h"
#include "server_compare.h"
#include "src/engine/weights.h"
#include "src/server/metrics_printer.h"
#include "src/server/request_queue.h"
#include "src/server/server.h"

namespace {

using server::Backend;
using server::Completion;
using server::Finish;
using server::Request;
using server::RequestQueue;
using server::Server;
using server::Step;
using server::Token;

constexpr int CONTEXT = 32;

// Lo que hizo el modelo de mentira, en orden: "+1" es un prompt en el lugar 1 y
// "0,1" un paso con los lugares 0 y 1. Lo escribe el planificador y la prueba
// lo lee despues de cerrar el servidor.
using Log = std::vector<std::string>;

// Contesta letras que dependen del prompt, de los tokens que ya recibio y de
// los numeros al azar: si el servidor mezclara dos peticiones, o repitiera o
// saltara un paso, el texto seria otro. Un prompt que empieza con un digito d
// cierra el texto despues de d tokens.
class ToyBackend : public Backend {
 public:
  ToyBackend(int slots, Log* log, std::function<void()> before_step)
      : owner_(std::this_thread::get_id()),
        log_(log),
        before_step_(std::move(before_step)),
        slots_(static_cast<std::size_t>(slots)) {
  }

  int context() const override {
    return CONTEXT;
  }

  Token start(int slot,
              const std::vector<Token>& prompt,
              const server::Sampling&,
              float u) override {
    EXPECT_TRUE(std::this_thread::get_id() == owner_);
    if (prompt.front() == '!') {
      throw std::runtime_error("el prompt no se puede procesar");
    }
    if (log_ != nullptr) {
      log_->push_back("+" + std::to_string(slot));
    }
    Slot& state = slots_.at(static_cast<std::size_t>(slot));
    state = {};
    state.left = prompt.front() >= '0' && prompt.front() <= '9' ? prompt.front() - '0' : 1000;
    for (const Token token : prompt) {
      state.hash = mix(state.hash, token);
    }
    return choose(state, u);
  }

  std::vector<Token> step(const std::vector<Step>& steps) override {
    EXPECT_TRUE(std::this_thread::get_id() == owner_);
    if (before_step_) {
      before_step_();
    }
    std::string entry;
    std::vector<Token> next;
    for (const Step& step : steps) {
      entry += (entry.empty() ? "" : ",") + std::to_string(step.slot);
      Slot& state = slots_.at(static_cast<std::size_t>(step.slot));
      state.hash = mix(state.hash, step.token);
      next.push_back(choose(state, step.u));
    }
    if (log_ != nullptr) {
      log_->push_back(entry);
    }
    return next;
  }

 private:
  struct Slot {
    std::uint32_t hash = 7;
    int left = 0;
  };

  static std::uint32_t mix(std::uint32_t hash, std::uint32_t value) {
    return (hash ^ value) * 16777619u + 11u;
  }

  static Token choose(Slot& state, float u) {
    if (state.left-- == 0) {
      return bpe::END_OF_TEXT;
    }
    const auto noise = static_cast<std::uint32_t>(u * 1048576.f);
    return static_cast<Token>('a' + (mix(state.hash, noise) >> 8) % 26);
  }

  const std::thread::id owner_;
  Log* const log_;
  const std::function<void()> before_step_;
  std::vector<Slot> slots_;
};

server::BackendFactory toy(Log* log = nullptr, std::function<void()> before_step = {}) {
  return [log, before_step](int slots) {
    return std::make_unique<ToyBackend>(slots, log, before_step);
  };
}

// Sin merges: cada byte es un token.
const bpe::Tokenizer& byte_tokenizer() {
  static const bpe::Tokenizer tokenizer(std::vector<bpe::Merge>{});
  return tokenizer;
}

Request request_of(const std::string& prompt, int max_tokens, std::uint64_t seed = 0) {
  Request request;
  request.prompt = prompt;
  request.max_tokens = max_tokens;
  request.seed = seed;
  return request;
}

template <class Exception>
bool fails_with(std::future<Completion> future) {
  try {
    static_cast<void>(future.get());
  } catch (const Exception&) {
    return true;
  } catch (...) {
    return false;
  }
  return false;
}

void test_queue() {
  RequestQueue<std::unique_ptr<int>> queue;
  EXPECT_TRUE(queue.take(4, false).empty());  // sin esperar, aunque no haya nada
  for (int i = 0; i < 5; ++i) {
    EXPECT_TRUE(queue.push(std::make_unique<int>(i)));
  }
  EXPECT_TRUE(queue.take(0, false).empty());
  auto taken = queue.take(2, true);
  EXPECT_TRUE(taken.size() == 2 && *taken[0] == 0 && *taken[1] == 1);
  queue.close();
  auto refused = std::make_unique<int>(9);
  EXPECT_TRUE(!queue.push(std::move(refused)));
  EXPECT_TRUE(refused != nullptr && *refused == 9);  // la cola no se lo quedo
  taken = queue.take(10, true);                      // cerrada, entrega lo que tenia
  EXPECT_TRUE(taken.size() == 3 && *taken[0] == 2 && *taken[2] == 4);
  EXPECT_TRUE(queue.take(10, true).empty());  // y despues no se queda esperando
}

void test_queue_wakes() {
  RequestQueue<int> queue;
  std::atomic<int> total{0};
  std::thread consumer([&] {
    for (std::vector<int> taken = queue.take(3, true); !taken.empty();
         taken = queue.take(3, true)) {
      for (const int value : taken) {
        total += value;
      }
    }
  });
  std::vector<std::thread> producers;
  for (int p = 0; p < 4; ++p) {
    producers.emplace_back([&queue] {
      for (int i = 1; i <= 100; ++i) {
        queue.push(int{i});
      }
    });
  }
  for (std::thread& producer : producers) {
    producer.join();
  }
  queue.close();
  consumer.join();
  EXPECT_TRUE(total == 4 * 5050);
}

// Con un solo lugar no hay con quien mezclarse: es la respuesta de referencia.
Completion alone(const Request& request) {
  Server server(toy(), byte_tokenizer(), 1);
  return server.submit(request).get();
}

void test_many_clients() {
  constexpr int CLIENTS = 8;
  constexpr int REQUESTS = 25;
  std::vector<Request> requests;
  for (int i = 0; i < CLIENTS * REQUESTS; ++i) {
    const std::string start = i % 3 == 0 ? std::to_string(i % 10) : "p";
    requests.push_back(request_of(start + std::to_string(i), 1 + i % 17, 1000 + i / 2));
  }
  std::vector<Completion> answers(requests.size());
  std::int64_t tokens = 0;
  Server server(toy(), byte_tokenizer(), 4);
  std::vector<std::thread> clients;
  for (int c = 0; c < CLIENTS; ++c) {
    clients.emplace_back([&, c] {
      std::vector<std::future<Completion>> futures;
      for (int r = 0; r < REQUESTS; ++r) {
        futures.push_back(server.submit(requests[static_cast<std::size_t>(c * REQUESTS + r)]));
      }
      for (int r = 0; r < REQUESTS; ++r) {
        answers[static_cast<std::size_t>(c * REQUESTS + r)] =
            futures[static_cast<std::size_t>(r)].get();
      }
    });
  }
  for (std::thread& client : clients) {
    client.join();
  }
  server.close();
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const Completion expected = alone(requests[i]);
    EXPECT_TRUE(answers[i].text == expected.text);
    EXPECT_TRUE(answers[i].finish == expected.finish);
    EXPECT_TRUE(answers[i].tokens == static_cast<int>(answers[i].text.size()));
    EXPECT_TRUE(answers[i].prompt_tokens == static_cast<int>(requests[i].prompt.size()));
    EXPECT_TRUE(answers[i].queue_ms >= 0.0);
    EXPECT_TRUE(answers[i].first_token_ms >= answers[i].queue_ms);
    EXPECT_TRUE(answers[i].total_ms >= answers[i].first_token_ms);
    tokens += answers[i].tokens;
  }
  const server::Metrics& metrics = server.metrics();
  EXPECT_TRUE(metrics.submitted == CLIENTS * REQUESTS);
  EXPECT_TRUE(metrics.completed == CLIENTS * REQUESTS);
  EXPECT_TRUE(metrics.failed == 0);
  EXPECT_TRUE(metrics.active == 0);
  EXPECT_TRUE(metrics.tokens == tokens);
  EXPECT_TRUE(metrics.step_entries <= 4 * metrics.steps);
}

// Con todo en la cola antes de que el modelo exista, el orden queda fijo.
void test_continuous_batching() {
  Log log;
  std::promise<void> ready;
  const server::BackendFactory factory = [&](int slots) {
    ready.get_future().wait();
    return toy(&log)(slots);
  };
  Server server(factory, byte_tokenizer(), 2);
  std::vector<std::future<Completion>> futures;
  for (const int tokens : {6, 2, 3}) {
    futures.push_back(server.submit(request_of("p" + std::to_string(tokens), tokens)));
  }
  ready.set_value();
  for (std::future<Completion>& future : futures) {
    future.wait();
  }
  server.close();
  // La tercera entra en el lugar de la segunda, sin esperar a la primera.
  const Log expected = {"+0", "+1", "0,1", "+1", "0,1", "0,1", "0", "0"};
  EXPECT_TRUE(log == expected);
  EXPECT_TRUE(server.metrics().steps == 5);
  EXPECT_TRUE(server.metrics().step_entries == 8);
}

// Una peticion que llega con el lote andando no espera a que termine.
void test_joins_a_running_batch() {
  Log log;
  Server* running = nullptr;
  std::promise<void> ready;
  std::future<Completion> late;
  int steps = 0;
  const auto submit_in_third_step = [&] {
    if (++steps == 3) {
      late = running->submit(request_of("tarde", 2));
    }
  };
  const server::BackendFactory factory = [&](int slots) {
    ready.get_future().wait();
    return toy(&log, submit_in_third_step)(slots);
  };
  Server server(factory, byte_tokenizer(), 4);
  running = &server;
  ready.set_value();
  server.submit(request_of("primera", 7)).wait();
  server.close();
  EXPECT_TRUE(late.get().tokens == 2);
  const Log expected = {"+0", "0", "0", "0", "+1", "0,1", "0", "0"};
  EXPECT_TRUE(log == expected);
}

void test_limits() {
  Log log;
  Server server(toy(&log), byte_tokenizer(), 2);
  // Un token sale del prefill, sin ningun paso.
  Completion answer = server.submit(request_of("hola", 1)).get();
  EXPECT_TRUE(answer.tokens == 1 && answer.finish == Finish::TokenLimit);
  EXPECT_TRUE(server.metrics().steps == 0);

  answer = server.submit(request_of("3 tokens", 50)).get();
  EXPECT_TRUE(answer.tokens == 3 && answer.finish == Finish::EndOfText);
  answer = server.submit(request_of("0 tokens", 50)).get();
  EXPECT_TRUE(answer.tokens == 0 && answer.text.empty() && answer.finish == Finish::EndOfText);

  // El ultimo token se elige cuando el contexto ya esta lleno.
  answer = server.submit(request_of("prompt", 500)).get();
  EXPECT_TRUE(answer.tokens == CONTEXT - 6 + 1 && answer.finish == Finish::ContextFull);
  answer = server.submit(request_of(std::string(CONTEXT, 'x'), 500)).get();
  EXPECT_TRUE(answer.tokens == 1 && answer.finish == Finish::ContextFull);

  // Sin prompt empieza un texto: el modelo recibe el fin del anterior.
  answer = server.submit(request_of("", 4)).get();
  EXPECT_TRUE(answer.prompt_tokens == 1 && answer.tokens == 4);

  const std::string first = server.submit(request_of("azar", 20, 1)).get().text;
  EXPECT_TRUE(server.submit(request_of("azar", 20, 1)).get().text == first);
  EXPECT_TRUE(server.submit(request_of("azar", 20, 2)).get().text != first);
}

void test_errors_reach_their_client() {
  Server server(toy(), byte_tokenizer(), 2);
  std::future<Completion> good = server.submit(request_of("buena", 20));
  EXPECT_TRUE(fails_with<std::invalid_argument>(server.submit(request_of("cero", 0))));
  Request bad_sampling = request_of("sampling", 5);
  bad_sampling.sampling.temperature = -1.f;
  EXPECT_TRUE(fails_with<std::invalid_argument>(server.submit(bad_sampling)));
  EXPECT_TRUE(
      fails_with<std::length_error>(server.submit(request_of(std::string(CONTEXT + 1, 'x'), 5))));
  // Mas que lugares: una que falla al entrar no se queda con el suyo.
  for (int i = 0; i < 5; ++i) {
    EXPECT_TRUE(fails_with<std::runtime_error>(server.submit(request_of("!", 5))));
  }
  EXPECT_TRUE(good.get().tokens == 20);
  EXPECT_TRUE(server.submit(request_of("otra", 3)).get().tokens == 3);
  server.close();
  EXPECT_TRUE(fails_with<std::runtime_error>(server.submit(request_of("tarde", 5))));
  EXPECT_TRUE(server.metrics().failed == 9);
  EXPECT_TRUE(server.metrics().completed == 2);
  EXPECT_TRUE(server.metrics().submitted == 11);
}

void test_step_failure() {
  // Fallan mas pasos que lugares: si alguno no se liberara, no quedaria ninguno.
  constexpr int FAILURES = 3;
  int steps = 0;
  const auto fail_at_first = [&steps] {
    if (++steps <= FAILURES) {
      throw std::runtime_error("se perdio la GPU");
    }
  };
  Server server(toy(nullptr, fail_at_first), byte_tokenizer(), 2);
  for (int i = 0; i < FAILURES; ++i) {
    EXPECT_TRUE(fails_with<std::runtime_error>(server.submit(request_of("falla", 5))));
  }
  std::vector<std::future<Completion>> futures;
  for (int i = 0; i < 4; ++i) {
    futures.push_back(server.submit(request_of("despues", 5)));
  }
  for (std::future<Completion>& future : futures) {
    EXPECT_TRUE(future.get().tokens == 5);
  }
}

void test_without_a_model() {
  const server::BackendFactory broken = [](int) -> std::unique_ptr<Backend> {
    throw std::runtime_error("no hay GPU");
  };
  Server server(broken, byte_tokenizer(), 2);
  EXPECT_TRUE(fails_with<std::runtime_error>(server.submit(request_of("una", 5))));
  EXPECT_TRUE(fails_with<std::runtime_error>(server.submit(request_of("otra", 5))));
  bool thrown = false;
  try {
    const Server none(toy(), byte_tokenizer(), 0);
  } catch (const std::invalid_argument&) {
    thrown = true;
  }
  EXPECT_TRUE(thrown);
}

void test_closing_finishes_the_work() {
  std::vector<std::future<Completion>> futures;
  {
    Server server(toy(), byte_tokenizer(), 2);
    for (int i = 0; i < 20; ++i) {
      futures.push_back(server.submit(request_of("p" + std::to_string(i), 10)));
    }
  }
  for (std::future<Completion>& future : futures) {
    EXPECT_TRUE(future.get().tokens == 10);
  }
  const Server unused(toy(), byte_tokenizer(), 2);  // se cierra sin haber hecho nada
}

void test_metrics_printer() {
  std::FILE* out = std::tmpfile();
  EXPECT_TRUE(out != nullptr);
  Server server(toy(), byte_tokenizer(), 2);
  const auto start = std::chrono::steady_clock::now();
  {
    const server::MetricsPrinter never(server.metrics(), std::chrono::hours(1), out);
  }
  // Se detiene sin esperar la hora.
  EXPECT_TRUE(std::chrono::steady_clock::now() - start < std::chrono::minutes(1));
  EXPECT_TRUE(std::ftell(out) == 0);
  // Lo que el servidor conto antes no se informa: estas 10 no tienen que aparecer.
  for (int i = 0; i < 10; ++i) {
    server.submit(request_of("p", 20)).wait();
  }
  {
    const server::MetricsPrinter often(server.metrics(), std::chrono::milliseconds(1), out);
    for (int i = 0; i < 5; ++i) {
      server.submit(request_of("p", 20)).wait();
      std::this_thread::sleep_for(std::chrono::milliseconds(3));
    }
  }
  EXPECT_TRUE(std::ftell(out) > 0);
  std::rewind(out);
  char line[256];
  int lines = 0;
  while (std::fgets(line, sizeof line, out) != nullptr) {
    double seconds = 0.0;
    long long active = 0;
    long long completed = 0;
    long long submitted = 0;
    long long steps = 0;
    long long tokens = 0;
    EXPECT_TRUE(std::sscanf(line,
                            "[%lf s] activas %lld | terminadas %lld de %lld | pasos %lld | "
                            "tokens %lld |",
                            &seconds,
                            &active,
                            &completed,
                            &submitted,
                            &steps,
                            &tokens) == 6);
    EXPECT_TRUE(completed >= 0 && completed <= submitted && submitted <= 5);
    EXPECT_TRUE(tokens >= 0 && tokens <= 5 * 20);
    EXPECT_TRUE(steps >= 0 && steps <= 5 * 20);
    ++lines;
  }
  EXPECT_TRUE(lines > 0);
  std::fclose(out);
}

void test_cpu_engine() {
  const engine::Weights weights = engine::random_weights(test::server_config(), 77);
  test::expect_same_as_alone(server::cpu_backend(weights), weights, byte_tokenizer(), 3, 12);
}

}

int main() {
  test_queue();
  test_queue_wakes();
  test_many_clients();
  test_continuous_batching();
  test_joins_a_running_batch();
  test_limits();
  test_errors_reach_their_client();
  test_step_failure();
  test_without_a_model();
  test_closing_finishes_the_work();
  test_metrics_printer();
  test_cpu_engine();
  return test::finish("server_test");
}
