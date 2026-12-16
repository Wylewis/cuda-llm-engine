#include <cstddef>
#include <stdexcept>
#include <string>

#include "src/engine/gpu_engine.h"
#include "src/server/backend.h"

namespace server {

namespace {

class GpuBackend : public Backend {
 public:
  GpuBackend(const engine::Weights& weights, int slots) : engine_(weights) {
    if (slots > engine_.max_batch()) {
      throw std::invalid_argument("el motor de GPU hace como mucho " +
                                  std::to_string(engine_.max_batch()) +
                                  " secuencias por paso y se pidieron " + std::to_string(slots));
    }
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
    engine::GpuCache& cache = caches_[static_cast<std::size_t>(slot)];
    cache.rewind(0);
    return engine_.prefill_and_choose(
        prompt.data(), static_cast<int>(prompt.size()), cache, sampling, u);
  }

  std::vector<Token> step(const std::vector<Step>& steps) override {
    std::vector<engine::BatchEntry> entries;
    for (const Step& step : steps) {
      entries.push_back(
          {&caches_[static_cast<std::size_t>(step.slot)], step.token, step.sampling, step.u});
    }
    return engine_.decode_batch(entries);
  }

 private:
  engine::GpuEngine engine_;
  std::vector<engine::GpuCache> caches_;
};

}

BackendFactory gpu_backend(const engine::Weights& weights) {
  return [&weights](int slots) {
    return std::make_unique<GpuBackend>(weights, slots);
  };
}

}
