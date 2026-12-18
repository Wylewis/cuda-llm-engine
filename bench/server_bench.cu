// El servidor entero con muchos clientes: tokens por segundo y cuanto espera
// cada respuesta, segun cuantos clientes hay y cuantos lugares tiene el lote.
// Cada cliente manda una peticion, espera su respuesta y manda la siguiente. Con
// --latencies guarda ademas lo que espero cada una, para ver como se reparte.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <future>
#include <iterator>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "cuda_compat.h"
#include "bench/gpu_clock.h"
#include "bench/harness.h"
#include "src/engine/weights.h"
#include "src/server/server.h"
#include "src/tokenizer/bpe.h"

namespace {

const char* const PROMPTS[] = {
    "Once upon a time, there was a little girl named Lily. She loved to play outside.",
    "Tom had a big red ball. He wanted to",
    "The sun was hot and the dog was",
    "One day, a bird saw a small fish in the water. The bird said, \"Hello, fish!\"",
    "Mom said, \"Please clean your room.\" But Ben",
    "There was a magic tree in the park. Every day, the children ran to the tree and",
    "Anna and Max were best friends. They liked to",
};

struct Load {
  int clients;
  int slots;
  int requests;  // en total, entre todos los clientes
  // Falso: los clientes mandan otra peticion recien cuando todos recibieron la
  // suya, que es lo que pasa si el lote entero entra y sale junto.
  bool continuous = true;
  // Cada peticion pide entre estos dos.
  int min_tokens = 16;
  int max_tokens = 112;
  std::size_t prompt_bytes = 1000;  // los prompts mas largos se cortan
};

// La peticion numero `index` es siempre la misma, la mande quien la mande.
server::Request make_request(const Load& load, int index) {
  server::Request request;
  request.prompt = PROMPTS[static_cast<std::size_t>(index) % std::size(PROMPTS)];
  request.prompt.resize(std::min(request.prompt.size(), load.prompt_bytes));
  const float length = engine::uniform(99, static_cast<std::uint64_t>(index));
  const int lengths = load.max_tokens - load.min_tokens + 1;
  request.max_tokens = load.min_tokens + static_cast<int>(length * static_cast<float>(lengths));
  request.sampling = {1.f, 0, 0.9f};
  request.seed = static_cast<std::uint64_t>(index);
  return request;
}

struct Outcome {
  double seconds = 0.0;
  std::int64_t tokens = 0;
  double mean_batch = 0.0;
  std::vector<server::Completion> completions;
};

Outcome run_load(server::Server& server, const Load& load) {
  Outcome outcome;
  outcome.completions.resize(static_cast<std::size_t>(load.requests));
  const std::int64_t steps = server.metrics().steps;
  const std::int64_t entries = server.metrics().step_entries;
  const auto start = std::chrono::steady_clock::now();
  if (load.continuous) {
    // Cada cliente toma la proxima de una lista comun: asi todos terminan casi
    // juntos y el lote no se mide vaciandose.
    std::atomic<int> next{0};
    std::vector<std::thread> clients;
    for (int client = 0; client < load.clients; ++client) {
      clients.emplace_back([&] {
        for (int i = next++; i < load.requests; i = next++) {
          outcome.completions[static_cast<std::size_t>(i)] =
              server.submit(make_request(load, i)).get();
        }
      });
    }
    for (std::thread& client : clients) {
      client.join();
    }
  } else {
    for (int begin = 0; begin < load.requests; begin += load.clients) {
      std::vector<std::future<server::Completion>> futures;
      for (int i = begin; i < std::min(begin + load.clients, load.requests); ++i) {
        futures.push_back(server.submit(make_request(load, i)));
      }
      for (std::size_t i = 0; i < futures.size(); ++i) {
        outcome.completions[static_cast<std::size_t>(begin) + i] = futures[i].get();
      }
    }
  }
  outcome.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  for (const server::Completion& completion : outcome.completions) {
    outcome.tokens += completion.tokens;
  }
  outcome.mean_batch =
      static_cast<double>(server.metrics().step_entries - entries) /
      static_cast<double>(std::max<std::int64_t>(server.metrics().steps - steps, 1));
  return outcome;
}

double percentile_us(const Outcome& outcome, double server::Completion::* field, double q) {
  std::vector<double> values;
  for (const server::Completion& completion : outcome.completions) {
    values.push_back(1e3 * completion.*field);
  }
  std::sort(values.begin(), values.end());
  return bench::quantile(values, q);
}

struct Row {
  std::string name;
  Load load;
  double tokens_per_second;
  double mean_batch;
  std::map<std::string, double> latency_us;
};

}

int main(int argc, char** argv) {
  std::string model = "models/tinystories";
  std::string latencies_path;
  const bench::Options options = bench::parse_options(
      argc,
      argv,
      {{"--model", "CARPETA", "modelo que se mide (models/tinystories)", &model},
       {"--latencies", "ARCHIVO", "CSV con cada peticion de la ultima corrida", &latencies_path}});
  std::ofstream latencies_file;
  if (!latencies_path.empty()) {
    latencies_file.open(latencies_path);
    latencies_file << "variant,clients,slots,request,tokens,queue_ms,first_token_ms,total_ms\n";
  }
  // Con --quick, un modelo minimo con pesos al azar que sabe leer los prompts.
  engine::Config small;
  small.vocab_size = bpe::BYTE_TOKENS;
  small.d_model = 16;
  small.n_layers = 1;
  small.n_heads = 2;
  small.context = 128;
  small.conv_width = 2;
  const engine::Weights weights = options.quick ? engine::random_weights(small, 1)
                                                : engine::Weights::load(model + "/weights.bin");
  const bpe::Tokenizer tokenizer(options.quick ? std::vector<bpe::Merge>{}
                                               : bpe::load_merges(model + "/merges.txt"));

  bench::Report report("server",
                       "cuantos tokens por segundo entrega el servidor y cuanto espera cada uno",
                       options,
                       bench::gpu_environment());
  std::vector<Row> rows;
  const auto measure = [&](const std::string& name, bool gpu, const Load& load) {
    server::Server server(
        gpu ? server::gpu_backend(weights) : server::cpu_backend(weights), tokenizer, load.slots);
    struct Latency {
      const char* name;
      double server::Completion::* field;
      double q;
    };
    const Latency latencies[] = {
        {"queue_p50", &server::Completion::queue_ms, 0.5},
        {"queue_p95", &server::Completion::queue_ms, 0.95},
        {"first_token_p50", &server::Completion::first_token_ms, 0.5},
        {"first_token_p95", &server::Completion::first_token_ms, 0.95},
        {"total_p50", &server::Completion::total_ms, 0.5},
        {"total_p95", &server::Completion::total_ms, 0.95},
    };
    std::vector<double> per_token;
    std::map<std::string, std::vector<double>> samples;
    double mean_batch = 0.0;
    for (int run = -options.warmup; run < options.runs; ++run) {
      const Outcome outcome = run_load(server, load);
      if (run < 0) {
        continue;
      }
      if (latencies_file.is_open() && run == options.runs - 1) {
        for (std::size_t i = 0; i < outcome.completions.size(); ++i) {
          const server::Completion& completion = outcome.completions[i];
          latencies_file << name << ',' << load.clients << ',' << load.slots << ',' << i << ','
                         << completion.tokens << ',' << completion.queue_ms << ','
                         << completion.first_token_ms << ',' << completion.total_ms << '\n';
        }
      }
      per_token.push_back(1e6 * outcome.seconds / static_cast<double>(outcome.tokens));
      mean_batch += outcome.mean_batch / options.runs;
      for (const Latency& latency : latencies) {
        samples[latency.name].push_back(percentile_us(outcome, latency.field, latency.q));
      }
    }
    const std::string params =
        "clients=" + std::to_string(load.clients) + " slots=" + std::to_string(load.slots);
    const bench::Stats stats = bench::summarize(per_token, 1);
    report.add(name + "_per_token", params, stats);
    Row row{name, load, 1e6 / stats.median_us, mean_batch, {}};
    for (const Latency& latency : latencies) {
      const bench::Stats spread = bench::summarize(samples[latency.name], 1);
      report.add(name + "_" + latency.name, params, spread);
      row.latency_us[latency.name] = spread.median_us;
    }
    rows.push_back(row);
  };

  if (options.quick) {
    measure("gpu", true, {2, 2, 2, true, 1, 3, 4});
    measure("gpu_whole_batch", true, {2, 2, 2, false, 1, 3, 4});
    measure("cpu", false, {2, 2, 4, true, 1, 3, 4});
  } else {
    // Cuantos clientes, con un lugar para cada uno. Con mas clientes hay mas
    // peticiones, para que el lote este lleno casi todo el tiempo.
    const std::vector<Load> loads = {{1, 1, 64}, {4, 4, 256}, {16, 16, 512}, {64, 64, 1024}};
    for (const Load& load : loads) {
      measure("gpu", true, load);
    }
    // Cuantos lugares, con 64 clientes esperando.
    measure("gpu", true, {64, 1, 256});
    measure("gpu", true, {64, 4, 256});
    measure("gpu", true, {64, 16, 512});
    for (Load load : loads) {
      if (load.clients > 1) {
        load.continuous = false;
        measure("gpu_whole_batch", true, load);
      }
    }
    measure("cpu", false, {1, 1, 32});
    measure("cpu", false, {16, 16, 64});
  }

  latencies_file.close();
  if (!latencies_path.empty() && !latencies_file) {
    std::fprintf(stderr, "no se pudo escribir en %s\n", latencies_path.c_str());
    return 1;
  }

  std::printf(
      "\nmedianas de las corridas, en milisegundos\n"
      "%-16s %8s %8s %10s %10s %17s %17s %17s\n",
      "",
      "clientes",
      "lugares",
      "tokens/s",
      "lote medio",
      "cola p50 p95",
      "1er token p50 p95",
      "total p50 p95");
  for (const Row& row : rows) {
    const auto ms = [&row](const char* name) {
      return row.latency_us.at(name) / 1e3;
    };
    std::printf("%-16s %8d %8d %10.0f %10.1f %8.1f %8.1f %8.1f %8.1f %8.1f %8.1f\n",
                row.name.c_str(),
                row.load.clients,
                row.load.slots,
                row.tokens_per_second,
                row.mean_batch,
                ms("queue_p50"),
                ms("queue_p95"),
                ms("first_token_p50"),
                ms("first_token_p95"),
                ms("total_p50"),
                ms("total_p95"));
  }
  if (!BY_BACKEND(true, false)) {
    std::printf("aviso: la GPU es la emulacion en CPU; sus tiempos no dicen nada de una GPU\n");
  }
  return 0;
}
