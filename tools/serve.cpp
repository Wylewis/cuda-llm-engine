// Una demostracion del servidor: varios hilos cliente le mandan prompts a la
// vez y cada uno espera sus respuestas, mientras se escriben las metricas.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <future>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "src/engine/weights.h"
#include "src/server/metrics_printer.h"
#include "src/server/server.h"
#include "src/tokenizer/bpe.h"

namespace {

struct Options {
  std::string model;
  bool cpu = false;
  int slots = 4;
  int clients = 4;
  int requests = 3;
  int tokens = 100;
  int period_ms = 100;
  int show = -1;  // cuantas respuestas se escriben; negativo, todas
  float temperature = 0.8f;
  float top_p = 0.9f;
};

// Ninguno termina en punto: el modelo aprendio que un punto sin espacio detras
// cierra el cuento, y contestaria vacio (entrada 28 de docs/bitacora.md).
const char* const PROMPTS[] = {
    "Once upon a time, there was a little girl named Lily. She",
    "Tom had a big red ball. He wanted to",
    "The sun was hot and the dog was",
    "One day, a bird saw a small fish in the",
    "Mom said, \"Please clean your room.\" But Ben",
    "There was a magic tree in the park. Every day,",
    "Anna and Max were best friends. They liked to",
};

void print_usage() {
  const Options defaults;
  std::printf(
      "uso: serve [OPCIONES] MODELO\n"
      "  MODELO           carpeta con weights.bin y merges.txt, por ejemplo models/tinystories\n"
      "  --cpu            usa el motor de CPU; si no, el de GPU (sin CUDA, su emulacion, lenta)\n"
      "  --slots N        cuantas peticiones se atienden a la vez (%d)\n"
      "  --clients N      cuantos hilos cliente (%d)\n"
      "  --requests N     cuantas peticiones manda cada uno (%d)\n"
      "  --tokens N       cuantos tokens se generan como mucho en cada una (%d)\n"
      "  --temperature T  0 elige siempre el token mas probable (%.1f)\n"
      "  --top-p P        (%.1f)\n"
      "  --period MS      cada cuanto se escriben las metricas (%d)\n"
      "  --show N         escribe solo las primeras N respuestas; las demas se cuentan igual\n"
      "Las respuestas salen a medida que llegan; las metricas, por la salida de error.\n",
      defaults.slots,
      defaults.clients,
      defaults.requests,
      defaults.tokens,
      defaults.temperature,
      defaults.top_p,
      defaults.period_ms);
}

int parse_count(const std::string& text) {
  char* end = nullptr;
  const long count = std::strtol(text.c_str(), &end, 10);
  if (text.empty() || *end != '\0' || count < 1 || count > 1000000) {
    throw std::invalid_argument("'" + text + "' no es una cantidad valida");
  }
  return static_cast<int>(count);
}

float parse_number(const std::string& text) {
  char* end = nullptr;
  const float number = std::strtof(text.c_str(), &end);
  if (text.empty() || *end != '\0') {
    throw std::invalid_argument("'" + text + "' no es un numero");
  }
  return number;
}

Options parse_options(const std::vector<std::string>& arguments) {
  Options options;
  for (std::size_t i = 0; i < arguments.size(); ++i) {
    const std::string& name = arguments[i];
    if (name.rfind("--", 0) != 0) {
      if (!options.model.empty()) {
        throw std::invalid_argument("sobra el argumento '" + name + "'");
      }
      options.model = name;
      continue;
    }
    if (name == "--cpu") {
      options.cpu = true;
      continue;
    }
    if (i + 1 == arguments.size()) {
      throw std::invalid_argument("falta el valor de " + name);
    }
    const std::string& value = arguments[++i];
    if (name == "--slots") {
      options.slots = parse_count(value);
    } else if (name == "--clients") {
      options.clients = parse_count(value);
    } else if (name == "--requests") {
      options.requests = parse_count(value);
    } else if (name == "--tokens") {
      options.tokens = parse_count(value);
    } else if (name == "--period") {
      options.period_ms = parse_count(value);
    } else if (name == "--show") {
      options.show = value == "0" ? 0 : parse_count(value);
    } else if (name == "--temperature") {
      options.temperature = parse_number(value);
    } else if (name == "--top-p") {
      options.top_p = parse_number(value);
    } else {
      throw std::invalid_argument("no existe la opcion " + name);
    }
  }
  if (options.model.empty()) {
    throw std::invalid_argument("falta la carpeta del modelo");
  }
  return options;
}

const char* name_of(server::Finish finish) {
  switch (finish) {
    case server::Finish::EndOfText:
      return "fin de texto";
    case server::Finish::TokenLimit:
      return "limite de tokens";
    case server::Finish::ContextFull:
      return "contexto lleno";
  }
  return "";
}

// En cuantos milisegundos ya habia llegado esa parte de las respuestas.
double percentile(std::vector<double> values, double share) {
  std::sort(values.begin(), values.end());
  return values[static_cast<std::size_t>(share * static_cast<double>(values.size() - 1))];
}

// Las respuestas de todos los clientes, para el resumen.
struct Results {
  std::mutex mutex;
  std::vector<server::Completion> completions;
  std::vector<std::string> errors;
};

// Un cliente: manda todas sus peticiones y despues espera cada respuesta.
void run_client(server::Server& server, const Options& options, int client, Results& results) {
  std::vector<std::string> prompts;
  std::vector<std::future<server::Completion>> futures;
  for (int i = 0; i < options.requests; ++i) {
    const int number = client * options.requests + i;
    server::Request request;
    request.prompt = PROMPTS[static_cast<std::size_t>(number) % std::size(PROMPTS)];
    request.max_tokens = options.tokens;
    request.sampling.temperature = options.temperature;
    request.sampling.top_p = options.top_p;
    request.seed = static_cast<std::uint64_t>(number);
    prompts.push_back(request.prompt);
    futures.push_back(server.submit(request));
  }
  for (std::size_t i = 0; i < futures.size(); ++i) {
    try {
      const server::Completion completion = futures[i].get();
      const std::lock_guard<std::mutex> lock(results.mutex);
      results.completions.push_back(completion);
      if (options.show >= 0 &&
          results.completions.size() > static_cast<std::size_t>(options.show)) {
        continue;
      }
      std::printf(
          "\n[cliente %d, peticion %zu] cola %.1f ms, primer token %.1f ms, total %.1f ms, "
          "%d tokens, %s\n%s%s\n",
          client,
          i,
          completion.queue_ms,
          completion.first_token_ms,
          completion.total_ms,
          completion.tokens,
          name_of(completion.finish),
          prompts[i].c_str(),
          completion.text.c_str());
    } catch (const std::exception& error) {
      const std::lock_guard<std::mutex> lock(results.mutex);
      results.errors.push_back(error.what());
    }
  }
}

int serve(const Options& options) {
  const bpe::Tokenizer tokenizer(bpe::load_merges(options.model + "/merges.txt"));
  const engine::Weights weights = engine::Weights::load(options.model + "/weights.bin");
  if (tokenizer.vocab_size() != weights.config().vocab_size) {
    throw std::runtime_error("el tokenizador tiene " + std::to_string(tokenizer.vocab_size()) +
                             " tokens y el modelo espera " +
                             std::to_string(weights.config().vocab_size));
  }
  server::Server server(options.cpu ? server::cpu_backend(weights) : server::gpu_backend(weights),
                        tokenizer,
                        options.slots);
  // El modelo se carga en el hilo del servidor. Una peticion corta espera a que
  // este listo: si no, los primeros tiempos serian los de cargarlo.
  server::Request first;
  first.max_tokens = 1;
  server.submit(first).wait();
  const server::Metrics& metrics = server.metrics();
  const std::int64_t first_tokens = metrics.tokens;
  const std::int64_t first_steps = metrics.steps;
  const std::int64_t first_entries = metrics.step_entries;

  Results results;
  const auto start = std::chrono::steady_clock::now();
  {
    const server::MetricsPrinter printer(
        server.metrics(), std::chrono::milliseconds(options.period_ms), stderr);
    std::vector<std::thread> clients;
    for (int client = 0; client < options.clients; ++client) {
      clients.emplace_back([&, client] {
        run_client(server, options, client, results);
      });
    }
    for (std::thread& client : clients) {
      client.join();
    }
  }
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  server.close();

  const double tokens = static_cast<double>(metrics.tokens - first_tokens);
  std::printf(
      "\nrespuestas   %zu de %d\n", results.completions.size(), options.clients * options.requests);
  std::printf("tokens       %.0f en %.2f s, %.0f por segundo\n", tokens, seconds, tokens / seconds);
  const std::int64_t steps = metrics.steps - first_steps;
  if (steps > 0) {
    std::printf(
        "lote medio   %.2f de %d lugares\n",
        static_cast<double>(metrics.step_entries - first_entries) / static_cast<double>(steps),
        options.slots);
  }
  if (!results.completions.empty()) {
    std::vector<double> first;
    std::vector<double> total;
    for (const server::Completion& completion : results.completions) {
      first.push_back(completion.first_token_ms);
      total.push_back(completion.total_ms);
    }
    std::printf("primer token la mitad antes de %.1f ms y el 95 %% antes de %.1f\n",
                percentile(first, 0.5),
                percentile(first, 0.95));
    std::printf("respuesta    la mitad antes de %.1f ms y el 95 %% antes de %.1f\n",
                percentile(total, 0.5),
                percentile(total, 0.95));
  }
  for (const std::string& error : results.errors) {
    std::fprintf(stderr, "error: %s\n", error.c_str());
  }
  return results.errors.empty() ? 0 : 1;
}

}

int main(int argc, char** argv) {
  const std::vector<std::string> arguments(argv + 1, argv + argc);
  if (arguments.empty() || arguments[0] == "--help") {
    print_usage();
    return arguments.empty() ? 2 : 0;
  }
  try {
    return serve(parse_options(arguments));
  } catch (const std::exception& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return 1;
  }
}
