#pragma once

// El tokenizador con varios hilos. Da exactamente los mismos merges y los
// mismos tokens que el de un hilo, con cualquier cantidad de hilos.

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "src/engine/thread_pool.h"
#include "src/tokenizer/bpe.h"

namespace bpe {

// Un texto partido en pedazos contiguos, uno por hilo. Cada hilo acorta el suyo
// en su lugar y los pedazos nunca se juntan, asi que entre merge y merge no se
// copia nada. Los pares que quedan a caballo de dos pedazos se resuelven antes
// de repartir, mirando solo los bordes.
class SplitTokens {
 public:
  // A lo sumo `parts` pedazos, todos con algo.
  SplitTokens(std::vector<Token> tokens, int parts);

  // Cuenta los pares, con una tabla por pedazo, y devuelve el mas frecuente, con
  // el mismo desempate que most_frequent_pair.
  PairCount most_frequent_pair(int vocab_size, engine::ThreadPool& pool);

  // Los dos pasos de most_frequent_pair, para medirlos por separado.
  void count_pairs(int vocab_size, engine::ThreadPool& pool);
  PairCount select(int vocab_size, engine::ThreadPool& pool) const;

  // Como replace_pair sobre el texto entero.
  void replace(Merge pair, Token merged, engine::ThreadPool& pool);

  std::size_t size() const;
  std::vector<Token> join() const;

 private:
  struct Part {
    std::size_t begin;
    std::size_t count;
  };

  std::vector<Token> tokens_;
  std::vector<Part> parts_;
  // counts_[p][left * vocab_size + right], solo con los pares del pedazo p y el
  // que forma su ultimo token con el primero del siguiente.
  std::vector<std::vector<std::uint32_t>> counts_;
};

// Como train y Tokenizer::encode, repartidos entre los hilos de `pool`.
std::vector<Merge> train(std::string_view text,
                         int merge_count,
                         engine::ThreadPool& pool,
                         std::vector<Token>* encoded = nullptr);
std::vector<Token> encode(const Tokenizer& tokenizer,
                          std::string_view text,
                          engine::ThreadPool& pool);

}
