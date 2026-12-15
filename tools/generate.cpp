// El modelo desde la linea de comandos: continua un texto con el motor de CPU,
// eligiendo cada vez el token mas probable.

#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/engine/cpu_engine.h"
#include "src/engine/cpu_kernels.h"
#include "src/engine/weights.h"
#include "src/tokenizer/bpe.h"

namespace {

constexpr int DEFAULT_TOKENS = 100;

void print_usage() {
  std::printf(
      "uso: generate MODELO PROMPT [TOKENS]\n"
      "  MODELO   carpeta con weights.bin y merges.txt, por ejemplo models/tinystories\n"
      "  PROMPT   el texto a continuar; vacio, empieza un texto nuevo\n"
      "  TOKENS   cuantos tokens generar como mucho (por defecto %d)\n"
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

double milliseconds_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
      .count();
}

int generate(const std::string& model, const std::string& prompt, int max_new) {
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

  const engine::CpuEngine engine(weights, engine::LinearKernel::Fast);
  engine::Cache cache = engine.new_cache();
  const auto prefill_start = std::chrono::steady_clock::now();
  std::vector<float> logits = engine.prefill(tokens.data(), prompt_tokens, cache);
  const double prefill_ms = milliseconds_since(prefill_start);

  const char* stop = "limite de tokens";
  std::vector<engine::Token> generated;
  const auto decode_start = std::chrono::steady_clock::now();
  while (static_cast<int>(generated.size()) < max_new) {
    const engine::Token token =
        static_cast<engine::Token>(engine::cpu::argmax(logits.data(), config.vocab_size));
    if (token == bpe::END_OF_TEXT) {
      stop = "fin de texto";
      break;
    }
    generated.push_back(token);
    if (cache.pos >= config.context) {
      stop = "contexto lleno";
      break;
    }
    logits = engine.decode_step(token, cache);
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
  if (argc < 3 || argc > 4) {
    print_usage();
    return argc == 2 && std::string(argv[1]) == "--help" ? 0 : 2;
  }
  try {
    const int max_new = argc == 4 ? parse_count(argv[3]) : DEFAULT_TOKENS;
    return generate(argv[1], argv[2], max_new);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "generate: %s\n", error.what());
    return 1;
  }
}
