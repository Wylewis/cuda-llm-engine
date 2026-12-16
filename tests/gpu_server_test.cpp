// El servidor con el motor de GPU: los mismos textos que de a uno en la CPU, y
// un lote mas grande que el que acepta el motor.

#include <future>
#include <stdexcept>
#include <vector>

#include "expect.h"
#include "server_compare.h"
#include "src/engine/weights.h"
#include "src/server/backend.h"
#include "src/server/server.h"

int main() {
  const engine::Config config = test::server_config();
  const engine::Weights weights = engine::random_weights(config, 77);
  const bpe::Tokenizer tokenizer(std::vector<bpe::Merge>{});
  test::expect_same_as_alone(server::gpu_backend(weights), weights, tokenizer, 3, 8);

  server::Server too_big(server::gpu_backend(weights), tokenizer, config.context + 1);
  std::future<server::Completion> refused = too_big.submit({});
  bool thrown = false;
  try {
    static_cast<void>(refused.get());
  } catch (const std::invalid_argument&) {
    thrown = true;
  }
  EXPECT_TRUE(thrown);
  return test::finish("gpu_server_test");
}
