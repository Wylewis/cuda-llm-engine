// El sampling de CPU: contra cuentas hechas a mano, contra las probabilidades
// que tiene que respetar, y la forma rapida contra la directa.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "expect.h"
#include "src/engine/sampling.h"

namespace {

using engine::Sampling;
using engine::Token;

// Los logits de unas probabilidades dadas.
std::vector<float> logits_of(const std::vector<float>& probabilities) {
  std::vector<float> logits;
  for (const float p : probabilities) {
    logits.push_back(std::log(p) + 3.f);  // sumar una constante no cambia nada
  }
  return logits;
}

int pick(const std::vector<float>& logits, const Sampling& sampling, float u) {
  const int size = static_cast<int>(logits.size());
  const Token sorted = engine::sample_sorted(logits.data(), size, sampling, u);
  EXPECT_TRUE(engine::sample(logits.data(), size, sampling, u) == sorted);
  return sorted;
}

void test_by_hand() {
  // De mas a menos probable: 2, 0, 3, 1.
  const std::vector<float> logits = logits_of({0.3f, 0.05f, 0.5f, 0.15f});
  EXPECT_TRUE(pick(logits, {0.f, 0, 1.f}, 0.99f) == 2);  // sin temperatura, el mayor
  EXPECT_TRUE(pick(logits, {1.f, 0, 1.f}, 0.49f) == 2);
  EXPECT_TRUE(pick(logits, {1.f, 0, 1.f}, 0.51f) == 0);
  EXPECT_TRUE(pick(logits, {1.f, 0, 1.f}, 0.81f) == 3);
  EXPECT_TRUE(pick(logits, {1.f, 0, 1.f}, 0.96f) == 1);
  // top_k = 2: quedan 0.5 y 0.3, que valen 0.625 y 0.375.
  EXPECT_TRUE(pick(logits, {1.f, 2, 1.f}, 0.62f) == 2);
  EXPECT_TRUE(pick(logits, {1.f, 2, 1.f}, 0.63f) == 0);
  EXPECT_TRUE(pick(logits, {1.f, 2, 1.f}, 0.999f) == 0);
  EXPECT_TRUE(pick(logits, {1.f, 1, 1.f}, 0.999f) == 2);
  EXPECT_TRUE(pick(logits, {1.f, 99, 1.f}, 0.96f) == 1);  // mas que el vocabulario
  // top_p = 0.6: 0.5 no alcanza, con 0.3 si. top_p = 0.4: alcanza el primero.
  EXPECT_TRUE(pick(logits, {1.f, 0, 0.6f}, 0.999f) == 0);
  EXPECT_TRUE(pick(logits, {1.f, 0, 0.4f}, 0.999f) == 2);
  // top_p se mide sobre lo que dejo top_k: con k = 2, 0.6 es menos que 0.625.
  EXPECT_TRUE(pick(logits, {1.f, 2, 0.6f}, 0.999f) == 2);
  // Con temperatura 0.5 las probabilidades van al cuadrado: 0.25 de 0.365.
  EXPECT_TRUE(pick(logits, {0.5f, 0, 1.f}, 0.68f) == 2);
  EXPECT_TRUE(pick(logits, {0.5f, 0, 1.f}, 0.69f) == 0);
  // En un empate va primero el de menor indice.
  EXPECT_TRUE(pick({1.f, 1.f, 1.f}, {0.f, 0, 1.f}, 0.5f) == 0);
  EXPECT_TRUE(pick({1.f, 1.f, 1.f}, {1.f, 2, 1.f}, 0.99f) == 1);
  EXPECT_TRUE(pick({5.f}, {1.f, 0, 1.f}, 0.5f) == 0);
}

// Con muchos numeros al azar cada token sale en proporcion a su probabilidad.
void test_frequencies() {
  const std::vector<float> probabilities = {0.4f, 0.1f, 0.2f, 0.25f, 0.05f};
  const std::vector<float> logits = logits_of(probabilities);
  constexpr int DRAWS = 200000;
  std::vector<int> counts(probabilities.size());
  for (int i = 0; i < DRAWS; ++i) {
    const float u = engine::uniform(7, static_cast<std::uint64_t>(i));
    ++counts[engine::sample(logits.data(), 5, {1.f, 0, 1.f}, u)];
  }
  for (std::size_t i = 0; i < counts.size(); ++i) {
    const double p = static_cast<double>(probabilities[i]);
    const double deviation = std::sqrt(p * (1.0 - p) / DRAWS);
    EXPECT_TRUE(std::fabs(static_cast<double>(counts[i]) / DRAWS - p) <= 5.0 * deviation);
  }
}

void test_fast_matches_sorted() {
  constexpr int VOCAB = 1024;
  int disagreements = 0;
  for (std::uint64_t seed = 0; seed < 300; ++seed) {
    std::vector<float> logits(VOCAB);
    for (int i = 0; i < VOCAB; ++i) {
      logits[static_cast<std::size_t>(i)] =
          12.f * engine::uniform(seed, static_cast<std::uint64_t>(i));
    }
    logits[100] = logits[900];  // un empate
    const float u = engine::uniform(seed, 5000);
    for (const Sampling& sampling : {Sampling{1.f, 0, 1.f},
                                     Sampling{0.7f, 40, 1.f},
                                     Sampling{1.f, 0, 0.9f},
                                     Sampling{1.3f, 50, 0.5f}}) {
      disagreements += engine::sample(logits.data(), VOCAB, sampling, u) ==
                               engine::sample_sorted(logits.data(), VOCAB, sampling, u)
                           ? 0
                           : 1;
    }
  }
  // Las dos suman el total en otro orden: en 1200 casos no deberia notarse.
  EXPECT_TRUE(disagreements == 0);
}

void test_uniform() {
  double sum = 0.0;
  bool in_range = true;
  for (std::uint64_t i = 0; i < 100000; ++i) {
    const float u = engine::uniform(42, i);
    in_range = in_range && u >= 0.f && u < 1.f;
    sum += static_cast<double>(u);
  }
  EXPECT_TRUE(in_range);
  EXPECT_TRUE(std::fabs(sum / 100000 - 0.5) < 0.005);
  EXPECT_TRUE(engine::uniform(42, 3) == engine::uniform(42, 3));
  EXPECT_TRUE(engine::uniform(42, 3) != engine::uniform(43, 3));
  EXPECT_TRUE(engine::uniform(42, 3) != engine::uniform(42, 4));
}

bool rejected(const Sampling& sampling) {
  try {
    engine::check_sampling(sampling);
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

void test_check() {
  EXPECT_TRUE(!rejected({0.f, 0, 1.f}));
  EXPECT_TRUE(!rejected({0.8f, 40, 0.9f}));
  EXPECT_TRUE(rejected({-1.f, 0, 1.f}));
  EXPECT_TRUE(rejected({std::nanf(""), 0, 1.f}));
  EXPECT_TRUE(rejected({1.f, -1, 1.f}));
  EXPECT_TRUE(rejected({1.f, 0, 0.f}));
  EXPECT_TRUE(rejected({1.f, 0, 1.1f}));
}

}

int main() {
  test_by_hand();
  test_frequencies();
  test_fast_matches_sorted();
  test_uniform();
  test_check();
  return test::finish("sampling_test");
}
