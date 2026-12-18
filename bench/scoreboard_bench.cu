// Los siete escenarios en que el enunciado compara el motor con PyTorch. Cada uno
// mide lo mismo que third_party/reference/bench_torch.py: los mismos tamanos, la
// misma eleccion del token y los mismos pesos.
//
//   scoreboard_bench --scale export/scale_1024x12 --corpus data/corpus.txt
//
// Con --side cpu mide en cambio el motor de CPU en los escenarios del modelo
// entero, S1, S2, S3 y S7, con un hilo y con varios: son las otras columnas de
// la tabla principal del reporte.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "cuda_compat.h"
#include "bench/bpe_corpus.h"
#include "bench/engine_model.h"
#include "bench/gpu_accuracy.h"
#include "bench/gpu_clock.h"
#include "bench/harness.h"
#include "src/engine/cpu_engine.h"
#include "src/engine/gpu_buffer.h"
#include "src/engine/gpu_engine.h"
#include "src/engine/gpu_opt_kernels.h"
#include "src/engine/gpu_sampling.h"
#include "src/engine/weights.h"
#include "src/server/server.h"
#include "src/tokenizer/bpe.h"
#include "src/tokenizer/bpe_threads.h"
#include "src/tokenizer/gpu_bpe.h"

namespace {

using engine::Config;
using engine::Token;
using engine::Weights;
using engine::gpu::Buffer;

const engine::Sampling TOP_P = {1.f, 0, 0.9f};

class Scoreboard {
 public:
  Scoreboard(const bench::Options& options, bench::Report& report)
      : options_(options), report_(report) {
  }

  // S1 y S2: un token mas para cada secuencia, con `context` - 1 tokens antes.
  void decode(const char* scenario, const Weights& weights, int batch, int context) {
    const Config& config = weights.config();
    const std::vector<Token> tokens = bench::sample_tokens(context, config.vocab_size, 7);
    engine::GpuEngine gpu(weights);
    std::vector<engine::GpuCache> caches;
    std::vector<engine::BatchEntry> entries;
    caches.reserve(static_cast<std::size_t>(batch));
    for (int i = 0; i < batch; ++i) {
      caches.push_back(gpu.new_cache());
      gpu.prefill(tokens.data(), context - 1, caches.back());
      entries.push_back({&caches.back(), tokens.back(), TOP_P, 0.5f});
    }
    const std::string params = std::string("scenario=") + scenario +
                               " batch=" + std::to_string(batch) +
                               " context=" + std::to_string(context);
    std::vector<float> logits;
    gpu.decode_batch(entries, &logits);
    const engine::CpuEngine cpu(weights, engine::LinearKernel::Fast, threads());
    engine::Cache cache = cpu.new_cache();
    const std::vector<float> expected = cpu.prefill(tokens.data(), context, cache);
    for (int i = 0; i < batch; ++i) {
      bench::check(params,
                   logits.data() + static_cast<std::size_t>(i) * expected.size(),
                   expected.data(),
                   expected.size(),
                   false,
                   accuracy_);
    }
    add(params, bench::measure_gpu(options_, [&] {
          for (engine::GpuCache& each : caches) {
            each.rewind(context - 1);
          }
          gpu.decode_batch(entries);
        }));
  }

  // S1 y S2 en la CPU, que hace las secuencias de un paso una tras otra.
  void decode_on_cpu(const char* scenario, const Weights& weights, int batch, int context) {
    const Config& config = weights.config();
    const std::vector<Token> tokens = bench::sample_tokens(context, config.vocab_size, 7);
    const std::string params = std::string("scenario=") + scenario +
                               " batch=" + std::to_string(batch) +
                               " context=" + std::to_string(context);
    // Las secuencias se arman una vez, con todos los hilos, y sirven a todos:
    // el motor da lo mismo con cualquier cantidad.
    const engine::CpuEngine filler(weights, engine::LinearKernel::Fast, threads());
    std::vector<engine::Cache> caches(static_cast<std::size_t>(batch), filler.new_cache());
    for (engine::Cache& cache : caches) {
      filler.prefill(tokens.data(), context - 1, cache);
    }
    for (const int count : thread_counts()) {
      const engine::CpuEngine cpu(weights, engine::LinearKernel::Fast, count);
      add(count, params, bench::measure_cpu(options_, [&] {
            for (engine::Cache& cache : caches) {
              cache.pos = context - 1;
              const std::vector<float> logits = cpu.decode_step(tokens.back(), cache);
              engine::sample(logits.data(), config.vocab_size, TOP_P, 0.5f);
            }
          }));
    }
  }

  // S3 en la CPU. El KV cache se reserva una vez, como hace bench_torch.py: con
  // 2 048 posiciones son 201 MB, y pedirlos de nuevo en cada corrida costaba mas
  // de un segundo que no es del modelo.
  void prefill_on_cpu(const Weights& weights, const std::vector<int>& lengths) {
    const Config& config = weights.config();
    const std::vector<Token> tokens = bench::sample_tokens(lengths.back(), config.vocab_size, 7);
    for (const int count : thread_counts()) {
      const engine::CpuEngine cpu(weights, engine::LinearKernel::Fast, count);
      engine::Cache cache = cpu.new_cache();
      for (const int length : lengths) {
        add(count,
            "scenario=S3 tokens=" + std::to_string(length),
            bench::measure_cpu(options_, [&] {
              bench::reset(cache);
              cpu.prefill(tokens.data(), length, cache);
            }));
      }
    }
  }

  // S7 con el motor de CPU detras del servidor.
  void serving_on_cpu(const Weights& weights,
                      const bpe::Tokenizer& tokenizer,
                      const std::string& corpus,
                      int clients,
                      int prompt,
                      int generated) {
    for (const int count : thread_counts()) {
      serving(server::cpu_backend(weights, count),
              count,
              tokenizer,
              corpus,
              clients,
              prompt,
              generated);
    }
  }

  // S3: el tiempo hasta el primer token.
  void prefill(const Weights& weights, const std::vector<int>& lengths) {
    const Config& config = weights.config();
    const std::vector<Token> tokens = bench::sample_tokens(lengths.back(), config.vocab_size, 7);
    engine::GpuEngine gpu(weights);
    engine::GpuCache cache = gpu.new_cache();
    const engine::CpuEngine cpu(weights, engine::LinearKernel::Fast, threads());
    for (const int length : lengths) {
      const std::string params = "scenario=S3 tokens=" + std::to_string(length);
      engine::Cache cpu_cache = cpu.new_cache();
      const std::vector<float> expected = cpu.prefill(tokens.data(), length, cpu_cache);
      std::vector<float> logits;
      const bench::Stats stats = bench::measure_gpu(options_, [&] {
        cache.rewind(0);
        logits = gpu.prefill(tokens.data(), length, cache);
      });
      bench::check(params, logits.data(), expected.data(), expected.size(), false, accuracy_);
      add(params, stats);
    }
  }

  // S4: la atencion sola, sin las capas lineales de antes y de despues.
  void attention(int n_heads, int head_dim, const std::vector<int>& lengths, int window) {
    const int d = n_heads * head_dim;
    const int longest = lengths.back();
    std::vector<float> qkv(static_cast<std::size_t>(longest) * 3 * d);
    std::uint32_t state = 5;
    for (float& value : qkv) {
      state = state * 1664525u + 1013904223u;
      value = static_cast<float>(state >> 8) / 8388608.0f - 1.0f;
    }
    // Claves y valores van como en el KV cache: [cabeza][posicion][dimension].
    const std::size_t cells = static_cast<std::size_t>(longest) * d;
    std::vector<float> keys(cells);
    std::vector<float> values(cells);
    for (int r = 0; r < longest; ++r) {
      for (int h = 0; h < n_heads; ++h) {
        for (int j = 0; j < head_dim; ++j) {
          const std::size_t from = static_cast<std::size_t>(r) * 3 * d + h * head_dim + j;
          const std::size_t to = (static_cast<std::size_t>(h) * longest + r) * head_dim + j;
          keys[to] = qkv[from + d];
          values[to] = qkv[from + 2 * d];
        }
      }
    }
    const Buffer<float> device_qkv(qkv.data(), qkv.size());
    const Buffer<float> device_keys(keys.data(), keys.size());
    const Buffer<float> device_values(values.data(), values.size());
    const Buffer<float> out(cells);
    for (const int band : {0, window}) {
      for (const int length : lengths) {
        add("scenario=S4 tokens=" + std::to_string(length) + " window=" + std::to_string(band),
            bench::measure_gpu(options_, [&] {
              engine::gpu::opt::attention(device_qkv.data(),
                                          3 * d,
                                          device_keys.data(),
                                          device_values.data(),
                                          out.data(),
                                          length,
                                          0,
                                          n_heads,
                                          head_dim,
                                          longest,
                                          band);
            }));
      }
    }
  }

  // S5: elegir con top-p. Cuenta tambien subir los parametros y bajar los tokens,
  // que bench_torch.py no hace: alli los tokens se quedan en la GPU.
  void sampling(int vocab, const std::vector<int>& batches) {
    for (const int batch : batches) {
      const std::size_t rows = static_cast<std::size_t>(batch);
      std::vector<float> logits(rows * static_cast<std::size_t>(vocab));
      std::uint32_t state = 9;
      for (float& value : logits) {
        // La suma de varios uniformes se parece a los normales de torch.randn.
        value = -3.f;
        for (int i = 0; i < 12; ++i) {
          state = state * 1664525u + 1013904223u;
          value += static_cast<float>(state >> 8) / 33554432.0f;
        }
      }
      const Buffer<float> device_logits(logits.data(), logits.size());
      const std::vector<engine::gpu::SampleRow> with(rows, {TOP_P, 0.5f});
      Buffer<engine::gpu::SampleRow> device_with(rows);
      const Buffer<Token> device_tokens(rows);
      std::vector<Token> tokens(rows);
      const bench::Stats stats = bench::measure_gpu(options_, [&] {
        device_with.upload(with.data(), rows);
        engine::gpu::sample(
            device_logits.data(), device_with.data(), device_tokens.data(), batch, vocab);
        device_tokens.download(tokens.data(), rows);
      });
      for (std::size_t r = 0; r < rows; ++r) {
        if (tokens[r] != engine::sample(logits.data() + r * vocab, vocab, TOP_P, 0.5f)) {
          std::fprintf(stderr, "S5: la GPU y la CPU eligen otro token en la fila %zu\n", r);
          std::exit(1);
        }
      }
      add("scenario=S5 batch=" + std::to_string(batch), stats);
    }
  }

  // S6: aprender los merges del corpus entero.
  void tokenizer(const std::string& corpus, int merge_count) {
    engine::ThreadPool pool(threads());
    const std::vector<bpe::Merge> expected = bpe::train(corpus, merge_count, pool);
    std::vector<bpe::Merge> merges;
    const bench::Stats stats = bench::measure_gpu(options_, [&] {
      merges = bpe::gpu::train(corpus, merge_count);
    });
    if (merges != expected) {
      std::fprintf(stderr, "S6: los merges no son los de la CPU\n");
      std::exit(1);
    }
    add("scenario=S6 merges=" + std::to_string(merge_count), stats);
  }

  // S7: el servidor con `clients` hilos, cada uno con un prompt de `prompt`
  // tokens y `generated` tokens nuevos. El tiempo es por token generado.
  void serving(const Weights& weights,
               const bpe::Tokenizer& tokenizer,
               const std::string& corpus,
               int clients,
               int prompt,
               int generated) {
    serving(server::gpu_backend(weights), 0, tokenizer, corpus, clients, prompt, generated);
  }

  void print_accuracy() const {
    std::printf("\nmayor diferencia con los logits de la CPU: %.3g, sobre valores de hasta %.3g\n",
                accuracy_.error,
                accuracy_.largest);
  }

 private:
  static int threads() {
    return static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  }

  // Con cuantos hilos se mide la CPU: uno, y 8 y 16 si la maquina los tiene. Si
  // tiene menos de 8, con todos los que tenga.
  std::vector<int> thread_counts() const {
    std::vector<int> counts = {1};
    for (const int count : {8, 16}) {
      if (!options_.quick && count <= threads()) {
        counts.push_back(count);
      }
    }
    if (counts.size() == 1 && threads() > 1) {
      counts.push_back(options_.quick ? 2 : threads());
    }
    return counts;
  }

  // El servidor con ese motor detras; `cpu_threads` es 0 si es el de GPU.
  void serving(const server::BackendFactory& backend,
               int cpu_threads,
               const bpe::Tokenizer& tokenizer,
               const std::string& corpus,
               int clients,
               int prompt,
               int generated) {
    server::Server server(backend, tokenizer, clients);
    const std::vector<server::Request> requests =
        make_requests(server, tokenizer, corpus, clients, prompt, generated);
    const auto serve_all = [&] {
      std::vector<std::thread> threads;
      for (const server::Request& request : requests) {
        threads.emplace_back([&server, &request] {
          server.submit(request).wait();
        });
      }
      for (std::thread& thread : threads) {
        thread.join();
      }
    };
    const bench::Stats stats = cpu_threads == 0 ? bench::measure_gpu(options_, serve_all)
                                                : bench::measure_cpu(options_, serve_all);
    bench::Stats per_token = stats;
    for (double* const us : {&per_token.min_us,
                             &per_token.q1_us,
                             &per_token.median_us,
                             &per_token.q3_us,
                             &per_token.max_us}) {
      *us /= clients * generated;
    }
    add(cpu_threads,
        "scenario=S7 clients=" + std::to_string(clients) + " prompt=" + std::to_string(prompt) +
            " generated=" + std::to_string(generated),
        per_token);
    std::printf("S7: %.0f tokens por segundo\n", 1e6 / per_token.median_us);
  }

  void add(const std::string& params, const bench::Stats& stats) {
    add(0, params, stats);
  }

  // La variante dice que motor es: el de GPU, la CPU en un hilo o con varios.
  void add(int cpu_threads, const std::string& params, const bench::Stats& stats) {
    if (cpu_threads == 0) {
      report_.add("engine", params, stats);
    } else if (cpu_threads == 1) {
      report_.add("cpu_seq", params, stats);
    } else {
      report_.add("cpu_mt", params + " threads=" + std::to_string(cpu_threads), stats);
    }
  }

  // El comienzo de un cuento distinto para cada cliente, cortado en `prompt`
  // tokens. Para que el trabajo sea el de PyTorch, que no se detiene en el fin
  // de texto, la semilla de cada uno es la primera con que genera todos los
  // suyos: el texto no depende de con quien comparta el lote.
  std::vector<server::Request> make_requests(server::Server& server,
                                             const bpe::Tokenizer& tokenizer,
                                             const std::string& corpus,
                                             int clients,
                                             int prompt,
                                             int generated) const {
    std::vector<server::Request> requests;
    std::size_t at = 0;
    while (static_cast<int>(requests.size()) < clients) {
      const std::size_t end = corpus.find(static_cast<char>(bpe::END_OF_TEXT), at);
      if (end == std::string::npos) {
        throw std::runtime_error("el corpus no tiene cuentos para todos los clientes");
      }
      std::vector<Token> story = tokenizer.encode(std::string_view(corpus).substr(at, end - at));
      at = end + 1;
      if (static_cast<int>(story.size()) < prompt) {
        continue;
      }
      story.resize(static_cast<std::size_t>(prompt));
      server::Request request;
      request.prompt = tokenizer.decode(story);
      request.max_tokens = generated;
      request.sampling = TOP_P;
      if (tokenizer.encode(request.prompt) != story) {
        continue;  // cortado ahi, el texto se codifica de otra manera
      }
      while (server.submit(request).get().tokens < generated && request.seed < 100) {
        ++request.seed;
      }
      requests.push_back(request);
    }
    return requests;
  }

  const bench::Options& options_;
  bench::Report& report_;
  bench::Accuracy accuracy_;
};

Config quick_config(int context) {
  Config config;
  config.vocab_size = bpe::BYTE_TOKENS;
  config.d_model = 16;
  config.n_layers = 1;
  config.n_heads = 1;
  config.context = context;
  config.conv_width = 4;
  return config;
}

}

int main(int argc, char** argv) {
  std::string trained_path = "models/tinystories";
  std::string scale_path = "export/scale_1024x12";
  std::string corpus_path = "data/corpus.txt";
  std::string side = "gpu";
  const bench::Options options = bench::parse_options(
      argc,
      argv,
      {{"--trained", "CARPETA", "el modelo entrenado (models/tinystories)", &trained_path},
       {"--scale", "CARPETA", "el modelo grande (export/scale_1024x12)", &scale_path},
       {"--corpus", "ARCHIVO", "el corpus (data/corpus.txt)", &corpus_path},
       {"--side", "gpu|cpu", "que motor se mide (gpu)", &side}});
  if (side != "gpu" && side != "cpu") {
    std::fprintf(stderr, "--side es gpu o cpu\n");
    return 2;
  }
  const std::string corpus = bench::load_corpus(options, corpus_path);
  bench::Report report("scoreboard",
                       "cuanto tarda el motor en los escenarios que se comparan con PyTorch",
                       options,
                       bench::gpu_environment());
  Scoreboard board(options, report);
  if (options.quick) {
    const Weights weights = engine::untrained_weights(quick_config(16), 1);
    board.decode("S1", weights, 1, 8);
    board.decode("S2", weights, 2, 8);
    board.prefill(weights, {4, 8});
    board.attention(1, 16, {8}, 4);
    board.sampling(64, {2});
    board.tokenizer(corpus.substr(0, 1000), 2);
    board.serving(weights, bpe::Tokenizer({}), corpus, 2, 4, 2);
    board.decode_on_cpu("S1", weights, 2, 8);
    board.prefill_on_cpu(weights, {4, 8});
    board.serving_on_cpu(weights, bpe::Tokenizer({}), corpus, 2, 4, 2);
  } else if (side == "cpu") {
    const Weights trained = Weights::load(trained_path + "/weights.bin");
    const bpe::Tokenizer tokenizer(bpe::load_merges(trained_path + "/merges.txt"));
    board.decode_on_cpu("S1", trained, 1, 32);
    board.decode_on_cpu("S1", trained, 1, 256);
    board.serving_on_cpu(trained, tokenizer, corpus, 16, 64, 64);
    const Weights scale = Weights::load(scale_path + "/weights.bin");
    board.decode_on_cpu("S2", scale, 1, 2048);
    board.decode_on_cpu("S2", scale, 16, 2048);
    board.prefill_on_cpu(scale, {512, 2048});
  } else {
    const Weights trained = Weights::load(trained_path + "/weights.bin");
    const bpe::Tokenizer tokenizer(bpe::load_merges(trained_path + "/merges.txt"));
    {
      const Weights scale = Weights::load(scale_path + "/weights.bin");
      board.decode("S1", trained, 1, 32);
      board.decode("S1", trained, 1, 256);
      board.decode("S2", scale, 1, 2048);
      board.decode("S2", scale, 16, 2048);
      board.prefill(scale, {512, 2048});
    }
    board.attention(16, 64, {512, 1024, 2048}, 128);
    board.sampling(1024, {1, 64});
    board.tokenizer(corpus, 768);
    board.serving(trained, tokenizer, corpus, 16, 64, 64);
  }
  board.print_accuracy();
  if (!BY_BACKEND(true, false)) {
    std::printf("aviso: esto es la emulacion en CPU; sus tiempos no dicen nada de una GPU\n");
  }
  return 0;
}
