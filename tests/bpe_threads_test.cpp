// El tokenizador con varios hilos contra el de un hilo: los mismos merges y los
// mismos tokens, con cualquier cantidad de hilos y corte donde corte el texto.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "expect.h"
#include "src/engine/thread_pool.h"
#include "src/tokenizer/bpe.h"
#include "src/tokenizer/bpe_threads.h"

namespace {

using bpe::Merge;
using bpe::Token;
using engine::ThreadPool;

struct Random {
  std::uint32_t state;

  std::uint32_t next(std::uint32_t limit) {
    state = state * 1664525u + 1013904223u;
    return (state >> 8) % limit;
  }
};

// Alfabetos chicos, para que haya empates y rachas largas de un mismo byte, que
// son las que cruzan los cortes.
std::string random_text(Random& random, std::uint32_t longest) {
  const std::uint32_t alphabet = 1 + random.next(4);
  const std::uint32_t length = random.next(longest);
  std::string text;
  for (std::uint32_t i = 0; i < length; ++i) {
    text += random.next(15) == 0 ? '\0' : static_cast<char>('a' + random.next(alphabet));
  }
  return text;
}

// Cada paso por separado, con cortes en todos lados: hay mas pedazos que hilos
// y a veces mas que tokens.
void test_steps() {
  Random random{7};
  ThreadPool pool(3);
  constexpr int VOCAB = 260;
  int replaced = 0;
  for (int trial = 0; trial < 600; ++trial) {
    std::vector<Token> expected = bpe::bytes_to_tokens(random_text(random, 40));
    bpe::SplitTokens split(expected, 1 + static_cast<int>(random.next(12)));
    EXPECT_TRUE(split.join() == expected);
    for (Token merged = 256; merged < VOCAB; ++merged) {
      std::vector<std::uint32_t> counts;
      bpe::count_pairs(expected.data(), expected.size(), VOCAB, counts);
      const bpe::PairCount best = bpe::most_frequent_pair(counts, VOCAB);
      const bpe::PairCount found = split.most_frequent_pair(VOCAB, pool);
      EXPECT_TRUE(found.count == best.count);
      EXPECT_TRUE(found.pair == best.pair);
      // No siempre el mas frecuente: tambien pares raros o que no estan.
      Merge pair = best.pair;
      if (random.next(3) == 0) {
        pair = {static_cast<Token>('a' + random.next(3)), static_cast<Token>('a' + random.next(3))};
      }
      const std::size_t before = expected.size();
      expected.resize(bpe::replace_pair(expected.data(), expected.size(), pair, merged));
      split.replace(pair, merged, pool);
      EXPECT_TRUE(split.size() == expected.size());
      EXPECT_TRUE(split.join() == expected);
      replaced += static_cast<int>(before - expected.size());
    }
  }
  EXPECT_TRUE(replaced > 3000);
}

// Una racha que ocupa pedazos enteros: cual token se fusiona con cual depende de
// donde empezo, varios pedazos atras.
void test_runs_across_parts() {
  ThreadPool pool(4);
  for (int length = 0; length < 40; ++length) {
    for (int parts = 1; parts < 14; ++parts) {
      for (const char* const start : {"", "b", "ab"}) {
        const std::string text = start + std::string(static_cast<std::size_t>(length), 'a') + "b";
        std::vector<Token> expected = bpe::bytes_to_tokens(text);
        bpe::SplitTokens split(expected, parts);
        const Merge pair{'a', 'a'};
        expected.resize(bpe::replace_pair(expected.data(), expected.size(), pair, 256));
        split.replace(pair, 256, pool);
        EXPECT_TRUE(split.join() == expected);
      }
    }
  }
}

void test_same_as_one_thread() {
  Random random{2027};
  std::size_t merges_compared = 0;
  for (const int threads : {1, 2, 3, 5, 8}) {
    ThreadPool pool(threads);
    for (int trial = 0; trial < 40; ++trial) {
      const std::string text = random_text(random, 400);
      const int merge_count = static_cast<int>(random.next(30));
      std::vector<Token> expected_tokens;
      const std::vector<Merge> expected = bpe::train(text, merge_count, &expected_tokens);
      std::vector<Token> tokens;
      EXPECT_TRUE(bpe::train(text, merge_count, pool, &tokens) == expected);
      EXPECT_TRUE(tokens == expected_tokens);
      EXPECT_TRUE(bpe::encode(bpe::Tokenizer(expected), text, pool) == expected_tokens);
      merges_compared += expected.size();
    }
  }
  EXPECT_TRUE(merges_compared > 500);
}

// Textos de varios bloques, con y sin donde cortarlos.
void test_encode_blocks() {
  Random random{99};
  ThreadPool pool(4);
  std::string stories;
  while (stories.size() < 100000) {
    stories += random_text(random, 3000);
    stories += '\0';
  }
  const bpe::Tokenizer tokenizer(bpe::train(stories.substr(0, 5000), 40));
  EXPECT_TRUE(bpe::encode(tokenizer, stories, pool) == tokenizer.encode(stories));
  stories.pop_back();  // sin el ultimo fin de texto
  EXPECT_TRUE(bpe::encode(tokenizer, stories, pool) == tokenizer.encode(stories));
  std::string unbroken;
  while (unbroken.size() < 50000) {
    unbroken += static_cast<char>('a' + random.next(3));
  }
  EXPECT_TRUE(bpe::encode(tokenizer, unbroken, pool) == tokenizer.encode(unbroken));
  EXPECT_TRUE(bpe::encode(tokenizer, "", pool).empty());
}

}

int main() {
  test_steps();
  test_runs_across_parts();
  test_same_as_one_thread();
  test_encode_blocks();
  return test::finish("bpe_threads_test");
}
