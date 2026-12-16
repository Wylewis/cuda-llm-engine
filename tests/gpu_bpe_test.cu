// El tokenizador de GPU contra el de CPU: exactamente los mismos merges y los
// mismos tokens, contando todo en cada merge o corrigiendo la tabla.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "cuda_compat.h"
#include "expect.h"
#include "src/tokenizer/bpe.h"
#include "src/tokenizer/gpu_bpe.h"

namespace {

using bpe::Merge;
using bpe::Token;
using bpe::gpu::Counting;

struct Random {
  std::uint32_t state;

  std::uint32_t next(std::uint32_t limit) {
    state = state * 1664525u + 1013904223u;
    return (state >> 8) % limit;
  }
};

// Alfabetos chicos: muchos empates, rachas de un mismo byte y fusiones pegadas.
std::string random_text(Random& random, std::uint32_t length) {
  const std::uint32_t alphabet = 1 + random.next(4);
  std::string text;
  for (std::uint32_t i = 0; i < length; ++i) {
    text += random.next(15) == 0 ? '\0' : static_cast<char>('a' + random.next(alphabet));
  }
  return text;
}

int compare(const std::string& text, int merge_count) {
  std::vector<Token> expected_tokens;
  const std::vector<Merge> expected = bpe::train(text, merge_count, &expected_tokens);
  for (const Counting counting : {Counting::Update, Counting::Recount}) {
    std::vector<Token> tokens;
    EXPECT_TRUE(bpe::gpu::train(text, merge_count, &tokens, counting) == expected);
    EXPECT_TRUE(tokens == expected_tokens);
  }
  EXPECT_TRUE(bpe::gpu::encode(bpe::Tokenizer(expected), text) == expected_tokens);
  return static_cast<int>(expected.size());
}

void test_random_texts() {
  Random random{41};
  int merges = 0;
  const int trials = BY_BACKEND(150, 25);
  for (int trial = 0; trial < trials; ++trial) {
    // Desde menos de un tramo de un hilo hasta varios bloques.
    const std::uint32_t longest = trial % 3 == 0 ? 40 : BY_BACKEND(40000, 2500);
    merges += compare(random_text(random, random.next(longest)), 1 + random.next(20));
  }
  EXPECT_TRUE(merges > 5 * trials);
}

// Una racha que cruza hilos y bloques: que token se fusiona con cual depende de
// donde empezo.
void test_long_runs() {
  for (const int length : {1, 2, 3, 15, 16, 17, 33, BY_BACKEND(9001, 1300)}) {
    compare("b" + std::string(static_cast<std::size_t>(length), 'a') + "bb", 12);
    compare(std::string(static_cast<std::size_t>(length), 'a'), 12);
  }
}

void test_edges() {
  compare("", 5);
  compare("a", 5);
  compare(std::string(50, '\0'), 5);  // el fin de texto no se fusiona
  compare("abababab", 0);
  bool thrown = false;
  try {
    bpe::gpu::train("abc", bpe::MAX_VOCAB_SIZE, nullptr);
  } catch (const std::invalid_argument&) {
    thrown = true;
  }
  EXPECT_TRUE(thrown);
}

}

int main() {
  test_random_texts();
  test_long_runs();
  test_edges();
  std::printf("backend: %s\n", CUDA_BACKEND);
  return test::finish("gpu_bpe_test");
}
