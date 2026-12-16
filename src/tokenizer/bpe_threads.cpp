#include "src/tokenizer/bpe_threads.h"

#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace bpe {

SplitTokens::SplitTokens(std::vector<Token> tokens, int parts) : tokens_(std::move(tokens)) {
  const std::size_t wanted = static_cast<std::size_t>(std::max(parts, 1));
  for (std::size_t p = 0; p < wanted; ++p) {
    const std::size_t begin = tokens_.size() * p / wanted;
    const std::size_t end = tokens_.size() * (p + 1) / wanted;
    if (begin < end) {
      parts_.push_back({begin, end - begin});
    }
  }
  counts_.resize(parts_.size());
}

void SplitTokens::count_pairs(int vocab_size, engine::ThreadPool& pool) {
  const std::size_t stride = static_cast<std::size_t>(vocab_size);
  pool.parallel_for(static_cast<int>(parts_.size()), 1, [&](int begin, int end) {
    for (std::size_t p = static_cast<std::size_t>(begin); p < static_cast<std::size_t>(end); ++p) {
      const Token* const tokens = tokens_.data() + parts_[p].begin;
      const std::size_t count = parts_[p].count;
      bpe::count_pairs(tokens, count, vocab_size, counts_[p]);
      if (p + 1 < parts_.size()) {
        ++counts_[p][tokens[count - 1] * stride + tokens_[parts_[p + 1].begin]];
      }
    }
  });
}

PairCount SplitTokens::select(int vocab_size, engine::ThreadPool& pool) const {
  const std::size_t stride = static_cast<std::size_t>(vocab_size);
  PairCount best{{0, 0}, 0};
  std::mutex mutex;
  pool.parallel_for(vocab_size, 16, [&](int begin, int end) {
    PairCount local{{0, 0}, 0};
    std::vector<std::uint32_t> row(stride);
    for (int left = std::max(begin, END_OF_TEXT + 1); left < end; ++left) {
      std::fill(row.begin(), row.end(), 0);
      for (std::size_t p = 0; p < parts_.size(); ++p) {
        const std::uint32_t* const counts = counts_[p].data() + left * stride;
        for (std::size_t right = 0; right < stride; ++right) {
          row[right] += counts[right];
        }
      }
      for (std::size_t right = END_OF_TEXT + 1; right < stride; ++right) {
        if (row[right] > local.count) {
          local = {{static_cast<Token>(left), static_cast<Token>(right)}, row[right]};
        }
      }
    }
    // Los hilos llegan en cualquier orden: el empate lo gana el par menor, como
    // si las filas se hubieran recorrido en orden.
    const std::lock_guard<std::mutex> lock(mutex);
    if (local.count > best.count ||
        (local.count == best.count && local.pair.left < best.pair.left)) {
      best = local;
    }
  });
  return best;
}

PairCount SplitTokens::most_frequent_pair(int vocab_size, engine::ThreadPool& pool) {
  count_pairs(vocab_size, pool);
  return select(vocab_size, pool);
}

void SplitTokens::replace(Merge pair, Token merged, engine::ThreadPool& pool) {
  // taken[p]: el primer token del pedazo p se fusiona con el ultimo del
  // anterior. Va de izquierda a derecha porque en "aaa", con el par "aa", cual
  // se fusiona depende de donde empezo la racha.
  std::vector<char> taken(parts_.size() + 1, 0);
  for (std::size_t p = 0; p + 1 < parts_.size(); ++p) {
    const Token* const tokens = tokens_.data() + parts_[p].begin;
    const std::size_t count = parts_[p].count;
    if (tokens[count - 1] != pair.left || tokens_[parts_[p + 1].begin] != pair.right) {
      continue;
    }
    std::size_t run = 1;
    if (pair.left == pair.right) {
      while (run < count && tokens[count - 1 - run] == pair.left) {
        ++run;
      }
      if (run == count && taken[p]) {
        --run;
      }
    }
    // Con una racha par el ultimo ya se fusiona dentro de su pedazo.
    taken[p + 1] = run % 2 == 1;
  }

  pool.parallel_for(static_cast<int>(parts_.size()), 1, [&](int begin, int end) {
    for (std::size_t p = static_cast<std::size_t>(begin); p < static_cast<std::size_t>(end); ++p) {
      const std::size_t first = taken[p] ? 1 : 0;
      const std::size_t last = taken[p + 1] ? 1 : 0;
      Part part{parts_[p].begin + first, parts_[p].count - first - last};
      Token* const tokens = tokens_.data() + part.begin;
      part.count = replace_pair(tokens, part.count, pair, merged);
      if (last == 1) {
        tokens[part.count++] = merged;
      }
      parts_[p] = part;
    }
  });
  parts_.erase(std::remove_if(parts_.begin(),
                              parts_.end(),
                              [](const Part& part) {
                                return part.count == 0;
                              }),
               parts_.end());
}

std::size_t SplitTokens::size() const {
  std::size_t total = 0;
  for (const Part& part : parts_) {
    total += part.count;
  }
  return total;
}

std::vector<Token> SplitTokens::join() const {
  std::vector<Token> joined;
  joined.reserve(size());
  for (const Part& part : parts_) {
    const auto begin = tokens_.begin() + static_cast<std::ptrdiff_t>(part.begin);
    joined.insert(joined.end(), begin, begin + static_cast<std::ptrdiff_t>(part.count));
  }
  return joined;
}

std::vector<Merge> train(std::string_view text,
                         int merge_count,
                         engine::ThreadPool& pool,
                         std::vector<Token>* encoded) {
  if (merge_count < 0 || BYTE_TOKENS + merge_count > MAX_VOCAB_SIZE) {
    throw std::invalid_argument("bpe::train: merge_count fuera de rango");
  }
  SplitTokens tokens(bytes_to_tokens(text), pool.threads());
  std::vector<Merge> merges;
  while (static_cast<int>(merges.size()) < merge_count) {
    // La tabla crece con el vocabulario: al principio entra en la cache.
    const int vocab_size = BYTE_TOKENS + static_cast<int>(merges.size());
    const PairCount best = tokens.most_frequent_pair(vocab_size, pool);
    if (best.count < 2) {
      break;
    }
    tokens.replace(best.pair, static_cast<Token>(vocab_size), pool);
    merges.push_back(best.pair);
  }
  if (encoded != nullptr) {
    *encoded = tokens.join();
  }
  return merges;
}

std::vector<Token> encode(const Tokenizer& tokenizer,
                          std::string_view text,
                          engine::ThreadPool& pool) {
  // Ningun merge usa el fin de texto, asi que lo que hay antes y despues de uno
  // se codifica por separado. Los bloques son chicos para que sus pasadas no
  // salgan de la cache.
  constexpr std::size_t BLOCK_BYTES = 16384;
  std::vector<std::string_view> blocks;
  for (std::size_t begin = 0; begin < text.size();) {
    std::size_t end = text.size();
    if (end - begin > BLOCK_BYTES) {
      end = text.find(static_cast<char>(END_OF_TEXT), begin + BLOCK_BYTES - 1);
      end = end == std::string_view::npos ? text.size() : end + 1;
    }
    blocks.push_back(text.substr(begin, end - begin));
    begin = end;
  }

  const int count = static_cast<int>(blocks.size());
  std::vector<std::vector<Token>> encoded(blocks.size());
  pool.parallel_for(count, 1, [&](int begin, int end) {
    for (std::size_t b = static_cast<std::size_t>(begin); b < static_cast<std::size_t>(end); ++b) {
      encoded[b] = tokenizer.encode(blocks[b]);
    }
  });

  // Donde empieza cada bloque en el resultado es la suma de los anteriores.
  std::vector<std::size_t> offsets(blocks.size() + 1, 0);
  for (std::size_t b = 0; b < blocks.size(); ++b) {
    offsets[b + 1] = offsets[b] + encoded[b].size();
  }
  std::vector<Token> tokens(offsets.back());
  pool.parallel_for(count, 1, [&](int begin, int end) {
    for (std::size_t b = static_cast<std::size_t>(begin); b < static_cast<std::size_t>(end); ++b) {
      std::copy(encoded[b].begin(),
                encoded[b].end(),
                tokens.begin() + static_cast<std::ptrdiff_t>(offsets[b]));
    }
  });
  return tokens;
}

}
