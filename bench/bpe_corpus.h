#pragma once

// El texto sobre el que corren los benchmarks del tokenizador.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "bench/harness.h"
#include "src/tokenizer/bpe.h"

namespace bench {

// Texto inventado, siempre el mismo y con la forma del corpus: cuentos de
// palabras que se repiten, cada uno terminado con el fin de texto. Es para
// --quick, que tiene que correr sin haber descargado nada.
inline std::string sample_corpus(std::size_t bytes) {
  static const char* const WORDS[] = {"the",
                                      "cat",
                                      "sat",
                                      "on",
                                      "a",
                                      "mat",
                                      "and",
                                      "dog",
                                      "ran",
                                      "to",
                                      "see",
                                      "little",
                                      "girl",
                                      "was",
                                      "happy",
                                      "day"};
  std::string text;
  std::uint32_t state = 12345;
  while (text.size() < bytes) {
    state = state * 1664525u + 1013904223u;
    text += WORDS[(state >> 10) % 16];
    if ((state >> 14) % 24 == 0) {
      text += '.';
      text += static_cast<char>(bpe::END_OF_TEXT);
    } else {
      text += ' ';
    }
  }
  text.resize(bytes);
  return text;
}

inline std::string load_corpus(const Options& options, const std::string& path) {
  if (options.quick) {
    return sample_corpus(1 << 16);
  }
  try {
    return bpe::read_file(path);
  } catch (const std::runtime_error&) {
    std::fprintf(stderr,
                 "no se pudo leer %s: el corpus se genera con python3 tools/prepare_corpus.py\n",
                 path.c_str());
    std::exit(1);
  }
}

}
