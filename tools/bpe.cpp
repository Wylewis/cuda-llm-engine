// El tokenizador desde la linea de comandos: aprender los merges de un texto,
// codificar un texto a tokens y decodificar tokens a texto.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "src/engine/thread_pool.h"
#include "src/tokenizer/bpe.h"
#include "src/tokenizer/bpe_threads.h"

namespace {

void print_usage() {
  std::printf(
      "uso:\n"
      "  bpe train TEXTO CANTIDAD MERGES   aprende CANTIDAD merges de TEXTO y los guarda en "
      "MERGES\n"
      "  bpe encode MERGES TEXTO TOKENS    codifica TEXTO y guarda los tokens en TOKENS\n"
      "  bpe decode MERGES TOKENS TEXTO    decodifica TOKENS y guarda el texto en TEXTO\n"
      "Los tokens se guardan como uint16 little-endian, el formato de reference/train.py.\n");
}

// Con todos los hilos de la maquina: el resultado no depende de cuantos sean.
int all_threads() {
  return static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
}

// Los bytes de un token, legibles en una terminal.
std::string printable(const std::string& bytes) {
  std::string text = "\"";
  for (const char character : bytes) {
    const unsigned char byte = static_cast<unsigned char>(character);
    if (byte == '\n') {
      text += "\\n";
    } else if (byte == '"' || byte == '\\') {
      text += '\\';
      text += character;
    } else if (byte >= 0x20 && byte < 0x7f) {
      text += character;
    } else {
      char escaped[8];
      std::snprintf(escaped, sizeof escaped, "\\x%02x", static_cast<unsigned>(byte));
      text += escaped;
    }
  }
  return text + "\"";
}

int train(const std::string& text_path, const std::string& count, const std::string& merges_path) {
  char* end = nullptr;
  const long merge_count = std::strtol(count.c_str(), &end, 10);
  if (count.empty() || *end != '\0' || merge_count < 0 || merge_count > bpe::MAX_VOCAB_SIZE) {
    throw std::invalid_argument("la cantidad de merges '" + count + "' no es valida");
  }
  const std::string text = bpe::read_file(text_path);

  const auto start = std::chrono::steady_clock::now();
  std::vector<bpe::Token> encoded;
  engine::ThreadPool pool(all_threads());
  const std::vector<bpe::Merge> merges =
      bpe::train(text, static_cast<int>(merge_count), pool, &encoded);
  const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
  bpe::save_merges(merges_path, merges);

  const bpe::Tokenizer tokenizer(merges);
  std::printf("texto     %s, %zu bytes\n", text_path.c_str(), text.size());
  std::printf(
      "merges    %zu de %ld pedidos, en %.2f s\n", merges.size(), merge_count, elapsed.count());
  std::printf("tokens    %zu", encoded.size());
  if (!encoded.empty()) {
    std::printf(", %.2f bytes por token", static_cast<double>(text.size()) / encoded.size());
  }
  std::printf("\nprimeros ");
  for (std::size_t i = 0; i < merges.size() && i < 12; ++i) {
    std::printf(" %s",
                printable(tokenizer.bytes(static_cast<bpe::Token>(bpe::BYTE_TOKENS + i))).c_str());
  }
  std::printf("\nultimos  ");
  for (std::size_t i = merges.size() > 6 ? merges.size() - 6 : 0; i < merges.size(); ++i) {
    std::printf(" %s",
                printable(tokenizer.bytes(static_cast<bpe::Token>(bpe::BYTE_TOKENS + i))).c_str());
  }
  std::printf("\nguardado  %s\n", merges_path.c_str());
  return 0;
}

int encode(const std::string& merges_path, const std::string& text_path, const std::string& out) {
  const bpe::Tokenizer tokenizer(bpe::load_merges(merges_path));
  const std::string text = bpe::read_file(text_path);
  engine::ThreadPool pool(all_threads());
  const std::vector<bpe::Token> tokens = bpe::encode(tokenizer, text, pool);
  bpe::save_tokens(out, tokens);
  std::printf("%s: %zu bytes -> %zu tokens en %s\n",
              text_path.c_str(),
              text.size(),
              tokens.size(),
              out.c_str());
  return 0;
}

int decode(const std::string& merges_path, const std::string& tokens_path, const std::string& out) {
  const bpe::Tokenizer tokenizer(bpe::load_merges(merges_path));
  const std::vector<bpe::Token> tokens = bpe::load_tokens(tokens_path);
  const std::string text = tokenizer.decode(tokens);
  bpe::write_file(out, text);
  std::printf("%s: %zu tokens -> %zu bytes en %s\n",
              tokens_path.c_str(),
              tokens.size(),
              text.size(),
              out.c_str());
  return 0;
}

}

int main(int argc, char** argv) {
  const std::string command = argc > 1 ? argv[1] : "";
  if (argc != 5 || (command != "train" && command != "encode" && command != "decode")) {
    print_usage();
    return command == "--help" ? 0 : 2;
  }
  try {
    if (command == "train") {
      return train(argv[2], argv[3], argv[4]);
    }
    if (command == "encode") {
      return encode(argv[2], argv[3], argv[4]);
    }
    return decode(argv[2], argv[3], argv[4]);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "bpe: %s\n", error.what());
    return 1;
  }
}
