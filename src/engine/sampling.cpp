#include "src/engine/sampling.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "src/engine/cpu_kernels.h"

namespace engine {

namespace {

struct Candidate {
  float weight;  // exp((logit - mayor logit) / temperatura), sin normalizar
  int token;
};

// Si `a` va despues que `b`: es menos probable, o igual y de mayor indice.
bool after(const Candidate& a, const Candidate& b) {
  return a.weight < b.weight || (a.weight == b.weight && a.token > b.token);
}

std::vector<Candidate> candidates_of(const float* logits, int vocab_size, float temperature) {
  const float highest = logits[cpu::argmax(logits, vocab_size)];
  std::vector<Candidate> candidates(static_cast<std::size_t>(vocab_size));
  for (int token = 0; token < vocab_size; ++token) {
    candidates[static_cast<std::size_t>(token)] = {
        std::exp((logits[token] - highest) / temperature), token};
  }
  return candidates;
}

// Elige entre los candidatos que `next()` entrega de mas a menos probable.
// `total` es la suma de todos, que sin top_k ya se conoce; con top_k es la de
// los primeros top_k y hay que haberla calculado.
template <class Next>
Token pick(Next&& next, int limit, double total, float top_p, float u) {
  std::vector<Candidate> kept;
  double mass = 0.0;
  while (static_cast<int>(kept.size()) < limit && (kept.empty() || mass < top_p * total)) {
    kept.push_back(next());
    mass += static_cast<double>(kept.back().weight);
  }
  const double target = static_cast<double>(u) * mass;
  double reached = 0.0;
  for (const Candidate& candidate : kept) {
    reached += static_cast<double>(candidate.weight);
    if (reached > target) {
      return static_cast<Token>(candidate.token);
    }
  }
  return static_cast<Token>(kept.back().token);
}

int limit_of(const Sampling& sampling, int vocab_size) {
  return sampling.top_k > 0 ? std::min(sampling.top_k, vocab_size) : vocab_size;
}

}

void check_sampling(const Sampling& sampling) {
  if (!std::isfinite(sampling.temperature) || sampling.temperature < 0.f) {
    throw std::invalid_argument("la temperatura tiene que ser un numero mayor o igual que 0");
  }
  if (sampling.top_k < 0) {
    throw std::invalid_argument("top_k no puede ser negativo");
  }
  if (!(sampling.top_p > 0.f && sampling.top_p <= 1.f)) {
    throw std::invalid_argument("top_p tiene que ser mayor que 0 y como mucho 1");
  }
}

float uniform(std::uint64_t seed, std::uint64_t index) {
  // splitmix64 sobre la semilla y la posicion.
  std::uint64_t z = seed + (index + 1) * 0x9E3779B97F4A7C15ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  z ^= z >> 31;
  // Los 24 bits mas altos: todos los float de esta forma son exactos.
  return static_cast<float>(z >> 40) / 16777216.0f;
}

Token sample_sorted(const float* logits, int vocab_size, const Sampling& sampling, float u) {
  if (sampling.temperature == 0.f) {
    return static_cast<Token>(cpu::argmax(logits, vocab_size));
  }
  std::vector<Candidate> candidates = candidates_of(logits, vocab_size, sampling.temperature);
  std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
    return after(b, a);
  });
  const int limit = limit_of(sampling, vocab_size);
  double total = 0.0;
  for (int i = 0; i < limit; ++i) {
    total += static_cast<double>(candidates[static_cast<std::size_t>(i)].weight);
  }
  std::size_t position = 0;
  return pick(
      [&] {
        return candidates[position++];
      },
      limit,
      total,
      sampling.top_p,
      u);
}

Token sample(const float* logits, int vocab_size, const Sampling& sampling, float u) {
  if (sampling.temperature == 0.f) {
    return static_cast<Token>(cpu::argmax(logits, vocab_size));
  }
  std::vector<Candidate> candidates = candidates_of(logits, vocab_size, sampling.temperature);
  const int limit = limit_of(sampling, vocab_size);
  if (limit < vocab_size) {
    std::nth_element(candidates.begin(),
                     candidates.begin() + limit,
                     candidates.end(),
                     [](const Candidate& a, const Candidate& b) {
                       return after(b, a);
                     });
    candidates.resize(static_cast<std::size_t>(limit));
  }
  double total = 0.0;
  for (const Candidate& candidate : candidates) {
    total += static_cast<double>(candidate.weight);
  }
  std::make_heap(candidates.begin(), candidates.end(), after);
  return pick(
      [&] {
        std::pop_heap(candidates.begin(), candidates.end(), after);
        const Candidate top = candidates.back();
        candidates.pop_back();
        return top;
      },
      limit,
      total,
      sampling.top_p,
      u);
}

}
