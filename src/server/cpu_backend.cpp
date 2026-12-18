#include "src/server/backend.h"

#include <cstddef>

#include "src/engine/cpu_engine.h"

namespace server {

namespace {

class CpuBackend : public Backend {
 public:
  CpuBackend(const engine::Weights& weights, int slots, int threads)
      : engine_(weights, engine::LinearKernel::Fast, threads) {
    for (int slot = 0; slot < slots; ++slot) {
      caches_.push_back(engine_.new_cache());
    }
  }

  int context() const override {
    return engine_.config().context;
  }

  Token start(int slot,
              const std::vector<Token>& prompt,
              const Sampling& sampling,
              float u) override {
    engine::Cache& cache = caches_[static_cast<std::size_t>(slot)];
    cache = engine_.new_cache();
    return choose(
        engine_.prefill(prompt.data(), static_cast<int>(prompt.size()), cache), sampling, u);
  }

  std::vector<Token> step(const std::vector<Step>& steps) override {
    std::vector<Token> next;
    for (const Step& step : steps) {
      engine::Cache& cache = caches_[static_cast<std::size_t>(step.slot)];
      next.push_back(choose(engine_.decode_step(step.token, cache), step.sampling, step.u));
    }
    return next;
  }

 private:
  Token choose(const std::vector<float>& logits, const Sampling& sampling, float u) const {
    return engine::sample(logits.data(), engine_.config().vocab_size, sampling, u);
  }

  engine::CpuEngine engine_;
  std::vector<engine::Cache> caches_;
};

}

BackendFactory cpu_backend(const engine::Weights& weights, int threads) {
  return [&weights, threads](int slots) {
    return std::make_unique<CpuBackend>(weights, slots, threads);
  };
}

}
