// El sampling de GPU contra el de CPU: con los mismos logits y el mismo numero
// al azar tiene que salir el mismo token. Los dos suman en otro orden y con
// otra precision, asi que si `u` cae justo en el limite entre dos tokens puede
// salir el de al lado: solo entonces se admite.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "cuda_compat.h"
#include "expect.h"
#include "src/engine/gpu_buffer.h"
#include "src/engine/gpu_sampling.h"

namespace {

using engine::Sampling;
using engine::Token;
using engine::gpu::Buffer;
using engine::gpu::SampleRow;

constexpr Token UNTOUCHED = 60000;

int compared = 0;
int on_the_edge = 0;

void check(int vocab_size, int count, std::uint64_t seed) {
  const Sampling kinds[] = {{0.f, 0, 1.f},
                            {1.f, 0, 1.f},
                            {0.7f, 40, 1.f},
                            {1.f, 0, 0.9f},
                            {1.3f, 50, 0.5f},
                            {1.f, 1, 1.f}};
  std::vector<float> logits(static_cast<std::size_t>(count) * vocab_size);
  for (std::size_t i = 0; i < logits.size(); ++i) {
    logits[i] = 12.f * engine::uniform(seed, i) - 4.f;
  }
  std::vector<SampleRow> rows;
  for (int r = 0; r < count; ++r) {
    if (vocab_size > 3) {
      // Un empate en el mayor: va primero el de menor indice.
      float* row = logits.data() + static_cast<std::size_t>(r) * vocab_size;
      row[vocab_size - 1] = 9.f;
      row[2] = 9.f;
    }
    rows.push_back({kinds[r % 6], engine::uniform(seed + 1, static_cast<std::uint64_t>(r))});
  }
  const Buffer<float> device_logits(logits.data(), logits.size());
  const Buffer<SampleRow> device_rows(rows.data(), rows.size());
  std::vector<Token> tokens(static_cast<std::size_t>(count) + 5, UNTOUCHED);
  const Buffer<Token> device_tokens(tokens.data(), tokens.size());
  engine::gpu::sample(
      device_logits.data(), device_rows.data(), device_tokens.data(), count, vocab_size);
  device_tokens.download(tokens.data(), tokens.size());
  for (int r = 0; r < count; ++r) {
    const float* row = logits.data() + static_cast<std::size_t>(r) * vocab_size;
    const SampleRow& with = rows[static_cast<std::size_t>(r)];
    const Token actual = tokens[static_cast<std::size_t>(r)];
    ++compared;
    if (actual != engine::sample(row, vocab_size, with.sampling, with.u)) {
      ++on_the_edge;
      EXPECT_TRUE(
          actual == engine::sample(row, vocab_size, with.sampling, with.u + 2e-6f) ||
          actual == engine::sample(row, vocab_size, with.sampling, std::fmax(0.f, with.u - 2e-6f)));
    }
  }
  for (std::size_t i = static_cast<std::size_t>(count); i < tokens.size(); ++i) {
    EXPECT_TRUE(tokens[i] == UNTOUCHED);
  }
}

}

int main() {
  // La emulacion ordena con hilos de CPU: ahi alcanza con pocas filas.
  check(1024, BY_BACKEND(3000, 12), 1);
  check(1, 6, 2);
  check(5, BY_BACKEND(600, 6), 3);
  check(700, BY_BACKEND(600, 6), 4);
  engine::gpu::sample(nullptr, nullptr, nullptr, 0, 1024);
  bool rejected = false;
  try {
    engine::gpu::sample(nullptr, nullptr, nullptr, 1, 1025);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  EXPECT_TRUE(rejected);
  std::printf("backend: %s | %d filas, %d con `u` en el limite entre dos tokens\n",
              CUDA_BACKEND,
              compared,
              on_the_edge);
  EXPECT_TRUE(on_the_edge * 200 <= compared);
  return test::finish("gpu_sampling_test");
}
