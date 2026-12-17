#include "src/server/server.h"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <utility>

#include "src/engine/range.h"

namespace server {

namespace {

double milliseconds(std::chrono::steady_clock::duration elapsed) {
  return std::chrono::duration<double, std::milli>(elapsed).count();
}

int checked_slots(int slots) {
  if (slots < 1) {
    throw std::invalid_argument("el servidor necesita al menos un lugar");
  }
  return slots;
}

}

Server::Server(BackendFactory factory, const bpe::Tokenizer& tokenizer, int slots)
    : factory_(std::move(factory)), tokenizer_(tokenizer), slots_(checked_slots(slots)) {
  for (int slot = slots_ - 1; slot >= 0; --slot) {
    free_slots_.push_back(slot);
  }
  scheduler_ = std::thread([this] {
    run();
  });
}

Server::~Server() {
  close();
}

void Server::close() {
  queue_.close();
  if (scheduler_.joinable()) {
    scheduler_.join();
  }
}

void Server::fail(std::promise<Completion>& promise, std::exception_ptr error) {
  metrics_.failed.fetch_add(1, std::memory_order_relaxed);
  promise.set_exception(std::move(error));
}

std::future<Completion> Server::submit(Request request) {
  Pending pending{std::move(request), {}, {}, Clock::now()};
  std::future<Completion> future = pending.promise.get_future();
  metrics_.submitted.fetch_add(1, std::memory_order_relaxed);
  try {
    engine::check_sampling(pending.request.sampling);
    if (pending.request.max_tokens < 1) {
      throw std::invalid_argument("hay que pedir al menos un token");
    }
    {
      const engine::Range range("tokenize");
      pending.prompt = tokenizer_.encode(pending.request.prompt);
    }
    if (pending.prompt.empty()) {
      // En el corpus cada texto termina con este token: despues empieza otro.
      pending.prompt.push_back(bpe::END_OF_TEXT);
    }
    if (!queue_.push(std::move(pending))) {
      throw std::runtime_error("el servidor esta cerrado");
    }
  } catch (...) {
    fail(pending.promise, std::current_exception());
  }
  return future;
}

void Server::run() {
  std::unique_ptr<Backend> backend;
  try {
    backend = factory_(slots_);
  } catch (...) {
    // Sin modelo no hay nada que hacer: cada peticion recibe el motivo.
    const std::exception_ptr error = std::current_exception();
    for (;;) {
      std::vector<Pending> arrivals = queue_.take(1, true);
      if (arrivals.empty()) {
        return;
      }
      fail(arrivals.front().promise, error);
    }
  }

  for (;;) {
    const bool idle = active_.empty();
    std::vector<Pending> arrivals = queue_.take(free_slots_.size(), idle);
    if (idle && arrivals.empty()) {
      return;
    }
    admit(*backend, std::move(arrivals));
    // Una peticion de un solo token termina ya con el prefill.
    retire();
    if (!active_.empty()) {
      decode(*backend);
      retire();
    }
  }
}

void Server::admit(Backend& backend, std::vector<Pending> arrivals) {
  for (Pending& arrival : arrivals) {
    Active active;
    active.pending = std::move(arrival);
    const Request& request = active.pending.request;
    const std::vector<Token>& prompt = active.pending.prompt;
    active.completion.queue_ms = milliseconds(Clock::now() - active.pending.submitted);
    try {
      if (prompt.size() > static_cast<std::size_t>(backend.context())) {
        throw std::length_error("el prompt tiene " + std::to_string(prompt.size()) +
                                " tokens y el contexto es de " + std::to_string(backend.context()));
      }
      active.slot = free_slots_.back();
      const Token token =
          backend.start(active.slot, prompt, request.sampling, engine::uniform(request.seed, 0));
      active.completion.first_token_ms = milliseconds(Clock::now() - active.pending.submitted);
      accept(active, token, backend.context());
    } catch (...) {
      fail(active.pending.promise, std::current_exception());
      continue;
    }
    free_slots_.pop_back();
    active_.push_back(std::move(active));
  }
  metrics_.active.store(static_cast<std::int64_t>(active_.size()), std::memory_order_relaxed);
}

void Server::decode(Backend& backend) {
  std::vector<Step> steps;
  for (const Active& active : active_) {
    const Request& request = active.pending.request;
    steps.push_back({active.slot,
                     active.generated.back(),
                     request.sampling,
                     engine::uniform(request.seed, active.generated.size())});
  }
  std::vector<Token> next;
  try {
    next = backend.step(steps);
  } catch (...) {
    // No se sabe en que estado quedaron sus caches: terminan todas con el error.
    for (Active& active : active_) {
      fail(active.pending.promise, std::current_exception());
      free_slots_.push_back(active.slot);
    }
    active_.clear();
    return;
  }
  metrics_.steps.fetch_add(1, std::memory_order_relaxed);
  metrics_.step_entries.fetch_add(static_cast<std::int64_t>(steps.size()),
                                  std::memory_order_relaxed);
  for (std::size_t i = 0; i < active_.size(); ++i) {
    accept(active_[i], next[i], backend.context());
  }
}

void Server::accept(Active& active, Token token, int context) {
  if (token == bpe::END_OF_TEXT) {
    active.completion.finish = Finish::EndOfText;
    active.done = true;
    return;
  }
  active.generated.push_back(token);
  metrics_.tokens.fetch_add(1, std::memory_order_relaxed);
  // El ultimo token todavia no ocupa una posicion: entra en el proximo paso.
  const std::size_t used = active.pending.prompt.size() + active.generated.size() - 1;
  if (active.generated.size() == static_cast<std::size_t>(active.pending.request.max_tokens)) {
    active.completion.finish = Finish::TokenLimit;
    active.done = true;
  } else if (used == static_cast<std::size_t>(context)) {
    active.completion.finish = Finish::ContextFull;
    active.done = true;
  }
}

void Server::retire() {
  const auto finished =
      std::stable_partition(active_.begin(), active_.end(), [](const Active& active) {
        return !active.done;
      });
  for (auto it = finished; it != active_.end(); ++it) {
    Completion& completion = it->completion;
    completion.text = tokenizer_.decode(it->generated);
    completion.prompt_tokens = static_cast<int>(it->pending.prompt.size());
    completion.tokens = static_cast<int>(it->generated.size());
    completion.total_ms = milliseconds(Clock::now() - it->pending.submitted);
    free_slots_.push_back(it->slot);
    // Antes de entregarla: quien la recibe ya la encuentra contada.
    metrics_.completed.fetch_add(1, std::memory_order_relaxed);
    it->pending.promise.set_value(std::move(completion));
  }
  active_.erase(finished, active_.end());
  metrics_.active.store(static_cast<std::int64_t>(active_.size()), std::memory_order_relaxed);
}

}
