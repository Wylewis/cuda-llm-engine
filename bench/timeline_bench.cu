// Lo que se mira con Nsight Systems: el servidor con una peticion sola y con un
// lote de 16. Sin el perfilador es un benchmark mas, y la diferencia entre las
// dos corridas es lo que cuesta mirar. Lo corre bench/timeline.sh.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "cuda_compat.h"
#include "bench/gpu_clock.h"
#include "bench/harness.h"
#include "src/engine/range.h"
#include "src/engine/weights.h"
#include "src/server/server.h"
#include "src/tokenizer/bpe.h"

namespace {

// Con los merges del modelo entrenado son 64 tokens.
const char* const PROMPT =
    "Once upon a time, there was a little girl named Lily. She loved to play outside in the park "
    "with her dog, Max. One day, they saw a big red ball under a tree. Lily wanted to take it "
    "home, "
    "but a boy ran to her and said, \"That is my ball!\" Lily was sad. She gave the ball to the "
    "boy "
    "and said, \"I am sorry.\" The boy smiled and";

// La misma peticion para cada cliente, con la primera semilla desde la suya con
// que genera todos los tokens que pide: asi todas las corridas hacen el mismo
// trabajo, aunque el modelo pueda cerrar antes el texto.
std::vector<server::Request> make_requests(server::Server& server,
                                           const std::string& prompt,
                                           int clients,
                                           int generated) {
  std::vector<server::Request> requests;
  for (int client = 0; client < clients; ++client) {
    server::Request request;
    request.prompt = prompt;
    request.max_tokens = generated;
    request.sampling = {1.f, 0, 0.9f};
    request.seed = static_cast<std::uint64_t>(1000 * client);
    while (server.submit(request).get().tokens < generated) {
      ++request.seed;
    }
    requests.push_back(std::move(request));
  }
  return requests;
}

// Cada cliente en su hilo manda su peticion y espera la respuesta.
void serve_all(server::Server& server, const std::vector<server::Request>& requests) {
  std::vector<std::thread> clients;
  for (const server::Request& request : requests) {
    clients.emplace_back([&server, &request] {
      server.submit(request).wait();
    });
  }
  for (std::thread& client : clients) {
    client.join();
  }
}

}

int main(int argc, char** argv) {
  std::string model = "models/tinystories";
  std::string merges = "models/tinystories/merges.txt";
  const bench::Options options = bench::parse_options(
      argc,
      argv,
      {{"--model", "CARPETA", "modelo que se mide (models/tinystories)", &model},
       {"--merges", "ARCHIVO", "los merges con que lee el prompt (los del entrenado)", &merges}});
  engine::Config small;
  small.vocab_size = bpe::BYTE_TOKENS;
  small.d_model = 16;
  small.n_layers = 1;
  small.n_heads = 2;
  small.context = 32;
  small.conv_width = 2;
  const engine::Weights weights = options.quick ? engine::random_weights(small, 1)
                                                : engine::Weights::load(model + "/weights.bin");
  const bpe::Tokenizer tokenizer(options.quick ? std::vector<bpe::Merge>{}
                                               : bpe::load_merges(merges));
  const std::string prompt = options.quick ? std::string(PROMPT).substr(0, 8) : PROMPT;
  const int prompt_tokens = static_cast<int>(tokenizer.encode(prompt).size());
  const int generated = options.quick ? 2 : 64;

  bench::Report report("timeline",
                       "cuanto tarda una peticion sola y cuanto un lote de 16, del submit al final",
                       options,
                       bench::gpu_environment());
  const std::string shape = "d_model=" + std::to_string(weights.config().d_model) +
                            " layers=" + std::to_string(weights.config().n_layers);
  for (const int clients : options.quick ? std::vector<int>{1, 2} : std::vector<int>{1, 16}) {
    server::Server server(server::gpu_backend(weights), tokenizer, clients);
    const std::vector<server::Request> requests = make_requests(server, prompt, clients, generated);
#ifdef __CUDACC__
    bench::cool_gpu(options);
#endif
    bench::ramp_gpu(options, [&] {
      serve_all(server, requests);
    });
    // bench/nsys_summary.py busca estos rangos por su nombre.
    const std::string window = "engine clients=" + std::to_string(clients);
    std::vector<double> samples;
    for (int run = 0; run < options.runs; ++run) {
      const engine::Range range(window.c_str());
      const auto start = std::chrono::steady_clock::now();
      serve_all(server, requests);
      samples.push_back(
          std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
              .count());
    }
    report.add("engine",
               shape + " clients=" + std::to_string(clients) + " prompt=" +
                   std::to_string(prompt_tokens) + " generated=" + std::to_string(generated),
               bench::summarize(samples, 1));
  }
  if (!BY_BACKEND(true, false)) {
    std::printf("aviso: la GPU es la emulacion en CPU; sus tiempos no dicen nada de una GPU\n");
  }
  return 0;
}
