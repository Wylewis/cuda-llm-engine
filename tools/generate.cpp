// El modelo desde la linea de comandos: continua un texto con el motor de CPU o
// con el de GPU, eligiendo cada vez el token mas probable o uno al azar.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/engine/cpu_engine.h"
#include "src/engine/gpu_engine.h"
#include "src/engine/sampling.h"
#include "src/engine/weights.h"
#include "src/tokenizer/bpe.h"

namespace {

constexpr int DEFAULT_TOKENS = 100;

void print_usage() {
  std::printf(
      "uso: generate [OPCIONES] MODELO PROMPT [TOKENS]\n"
      "  MODELO   carpeta con weights.bin y merges.txt, por ejemplo models/tinystories\n"
      "  PROMPT   el texto a continuar; vacio, empieza un texto nuevo\n"
      "  TOKENS   cuantos tokens generar como mucho (por defecto %d)\n"
      "  --gpu            usa el motor de GPU; compilado sin CUDA, su emulacion, que es lenta\n"
      "  --temperature T  elige al azar con esa temperatura; 0, la de por defecto, es siempre\n"
      "                   el token mas probable\n"
      "  --top-k K        solo entre los K mas probables\n"
      "  --top-p P        solo entre los primeros que juntan P de la probabilidad\n"
      "  --seed N         semilla del azar (por defecto 0): la misma da el mismo texto\n"
      "Escribe el prompt y su continuacion. Se detiene antes si el modelo cierra el texto o si\n"
      "se llena el contexto. Los tiempos salen por la salida de error.\n",
      DEFAULT_TOKENS);
}

int parse_count(const std::string& text) {
  char* end = nullptr;
  const long count = std::strtol(text.c_str(), &end, 10);
  if (text.empty() || *end != '\0' || count < 0 || count > 1000000) {
    throw std::invalid_argument("la cantidad de tokens '" + text + "' no es valida");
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

double milliseconds_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
      .count();
}

int position(const engine::Cache& cache) {
  return cache.pos;
}

int position(const engine::GpuCache& cache) {
  return cache.pos();
}

// Los dos motores tienen las mismas funciones; `make_engine` crea uno.
template <class MakeEngine>
int generate(const std::string& model,
             const std::string& prompt,
             int max_new,
             const engine::Sampling& sampling,
             std::uint64_t seed,
             MakeEngine&& make_engine) {
  const bpe::Tokenizer tokenizer(bpe::load_merges(model + "/merges.txt"));
  const engine::Weights weights = engine::Weights::load(model + "/weights.bin");
  const engine::Config& config = weights.config();
  if (tokenizer.vocab_size() != config.vocab_size) {
    throw std::runtime_error("el tokenizador tiene " + std::to_string(tokenizer.vocab_size()) +
                             " tokens y el modelo espera " + std::to_string(config.vocab_size));
  }

  // En el corpus cada texto termina con el fin de texto, asi que despues de
  // ese token el modelo empieza uno nuevo.
  std::vector<engine::Token> tokens = tokenizer.encode(prompt);
  if (tokens.empty()) {
    tokens.push_back(bpe::END_OF_TEXT);
  }
  const int prompt_tokens = static_cast<int>(tokens.size());
  if (prompt_tokens > config.context) {
    throw std::length_error("el prompt tiene " + std::to_string(prompt_tokens) +
                            " tokens y el contexto es de " + std::to_string(config.context));
  }

  const auto engine = make_engine(weights);
  auto cache = engine->new_cache();
  const auto prefill_start = std::chrono::steady_clock::now();
  std::vector<float> logits = engine->prefill(tokens.data(), prompt_tokens, cache);
  const double prefill_ms = milliseconds_since(prefill_start);

  const char* stop = "limite de tokens";
  std::vector<engine::Token> generated;
  const auto decode_start = std::chrono::steady_clock::now();
  while (static_cast<int>(generated.size()) < max_new) {
    const engine::Token token = engine::sample(
        logits.data(), config.vocab_size, sampling, engine::uniform(seed, generated.size()));
    if (token == bpe::END_OF_TEXT) {
      stop = "fin de texto";
      break;
    }
    generated.push_back(token);
    if (position(cache) >= config.context) {
      stop = "contexto lleno";
      break;
    }
    logits = engine->decode_step(token, cache);
  }
  const double decode_ms = milliseconds_since(decode_start);

  std::printf("%s%s\n", prompt.c_str(), tokenizer.decode(generated).c_str());
  std::fprintf(stderr, "prompt     %d tokens, prefill en %.1f ms\n", prompt_tokens, prefill_ms);
  std::fprintf(stderr, "generados  %zu tokens", generated.size());
  if (!generated.empty() && decode_ms > 0.0) {
    std::fprintf(stderr,
                 ", %.2f ms por token (%.0f tokens por segundo)",
                 decode_ms / static_cast<double>(generated.size()),
                 1000.0 * static_cast<double>(generated.size()) / decode_ms);
  }
  std::fprintf(stderr, "\nfin        %s\n", stop);
  return 0;
}

}

int main(int argc, char** argv) {
  std::vector<std::string> positional;
  bool gpu = false;
  engine::Sampling sampling;
  std::uint64_t seed = 0;
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string argument = argv[i];
      const auto value = [&] {
        if (i + 1 == argc) {
          throw std::invalid_argument("falta el valor de " + argument);
        }
        return std::string(argv[++i]);
      };
      if (argument == "--gpu") {
        gpu = true;
      } else if (argument == "--temperature") {
        sampling.temperature = parse_number(value());
      } else if (argument == "--top-k") {
        sampling.top_k = parse_count(value());
      } else if (argument == "--top-p") {
        sampling.top_p = parse_number(value());
      } else if (argument == "--seed") {
        seed = static_cast<std::uint64_t>(parse_count(value()));
      } else {
        positional.push_back(argument);
      }
    }
    if (positional.size() < 2 || positional.size() > 3) {
      print_usage();
      return positional.size() == 1 && positional[0] == "--help" ? 0 : 2;
    }
    engine::check_sampling(sampling);
    const int max_new = positional.size() == 3 ? parse_count(positional[2]) : DEFAULT_TOKENS;
    const auto run = [&](auto make_engine) {
      return generate(positional[0], positional[1], max_new, sampling, seed, make_engine);
    };
    if (gpu) {
      return run([](const engine::Weights& weights) {
        return std::make_unique<engine::GpuEngine>(weights);
      });
    }
    return run([](const engine::Weights& weights) {
      return std::make_unique<const engine::CpuEngine>(weights, engine::LinearKernel::Fast);
    });
  } catch (const std::exception& error) {
    std::fprintf(stderr, "generate: %s\n", error.what());
    return 1;
  }
}
