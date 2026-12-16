#pragma once

// El servidor con un motor de verdad contra el mismo bucle escrito a mano, de a
// una peticion y con el motor de CPU: los textos tienen que ser los mismos.

#include <cstddef>
#include <future>
#include <string>
#include <vector>

#include "expect.h"
#include "src/engine/cpu_engine.h"
#include "src/engine/sampling.h"
#include "src/engine/weights.h"
#include "src/server/server.h"
#include "src/tokenizer/bpe.h"

namespace test {

// Un token por byte, para usarlo con un tokenizador sin merges.
inline engine::Config server_config() {
  engine::Config config;
  config.vocab_size = bpe::BYTE_TOKENS;
  config.d_model = 16;
  config.n_layers = 2;
  config.n_heads = 2;
  config.context = 24;
  config.conv_width = 4;
  return config;
}

inline std::string generate_alone(const engine::CpuEngine& engine,
                                  const bpe::Tokenizer& tokenizer,
                                  const server::Request& request) {
  const std::vector<engine::Token> prompt = tokenizer.encode(request.prompt);
  engine::Cache cache = engine.new_cache();
  std::vector<float> logits = engine.prefill(prompt.data(), static_cast<int>(prompt.size()), cache);
  std::vector<engine::Token> generated;
  while (static_cast<int>(generated.size()) < request.max_tokens) {
    const engine::Token token = engine::sample(logits.data(),
                                               engine.config().vocab_size,
                                               request.sampling,
                                               engine::uniform(request.seed, generated.size()));
    if (token == bpe::END_OF_TEXT) {
      break;
    }
    generated.push_back(token);
    if (cache.pos >= engine.config().context) {
      break;
    }
    logits = engine.decode_step(token, cache);
  }
  return tokenizer.decode(generated);
}

inline void expect_same_as_alone(server::BackendFactory factory,
                                 const engine::Weights& weights,
                                 const bpe::Tokenizer& tokenizer,
                                 int slots,
                                 int count) {
  const engine::Sampling kinds[] = {{0.f, 0, 1.f}, {1.f, 0, 0.9f}, {0.8f, 20, 1.f}};
  std::vector<server::Request> requests;
  for (int i = 0; i < count; ++i) {
    server::Request request;
    request.prompt =
        std::string(static_cast<std::size_t>(1 + 5 * i % 13), static_cast<char>('a' + i));
    request.max_tokens = 1 + 7 * i % 30;  // algunas llenan el contexto
    request.sampling = kinds[i % 3];
    request.seed = static_cast<std::uint64_t>(40 + i);
    requests.push_back(request);
  }
  server::Server server(std::move(factory), tokenizer, slots);
  std::vector<std::future<server::Completion>> futures;
  for (const server::Request& request : requests) {
    futures.push_back(server.submit(request));
  }
  const engine::CpuEngine engine(weights);
  for (std::size_t i = 0; i < requests.size(); ++i) {
    EXPECT_TRUE(futures[i].get().text == generate_alone(engine, tokenizer, requests[i]));
  }
}

}
