#include "src/tokenizer/bpe.h"

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace bpe {

void count_pairs(const Token* tokens,
                 std::size_t count,
                 int vocab_size,
                 std::vector<std::uint32_t>& counts) {
  const std::size_t stride = static_cast<std::size_t>(vocab_size);
  counts.assign(stride * stride, 0);
  for (std::size_t i = 0; i + 1 < count; ++i) {
    ++counts[tokens[i] * stride + tokens[i + 1]];
  }
}

PairCount most_frequent_pair(const std::vector<std::uint32_t>& counts, int vocab_size) {
  const std::size_t stride = static_cast<std::size_t>(vocab_size);
  PairCount best{{0, 0}, 0};
  for (int left = 0; left < vocab_size; ++left) {
    if (left == END_OF_TEXT) {
      continue;
    }
    const std::uint32_t* row = counts.data() + left * stride;
    for (int right = 0; right < vocab_size; ++right) {
      // Los pares se recorren en orden creciente y solo gana uno estrictamente
      // mas frecuente: asi un empate lo gana el par menor.
      if (right != END_OF_TEXT && row[right] > best.count) {
        best = {{static_cast<Token>(left), static_cast<Token>(right)}, row[right]};
      }
    }
  }
  return best;
}

std::size_t replace_pair(Token* tokens, std::size_t count, Merge pair, Token merged) {
  std::size_t write = 0;
  std::size_t read = 0;
  while (read < count) {
    if (read + 1 < count && tokens[read] == pair.left && tokens[read + 1] == pair.right) {
      tokens[write++] = merged;
      read += 2;
    } else {
      tokens[write++] = tokens[read++];
    }
  }
  return write;
}

std::vector<Token> bytes_to_tokens(std::string_view text) {
  std::vector<Token> tokens(text.size());
  for (std::size_t i = 0; i < text.size(); ++i) {
    tokens[i] = static_cast<unsigned char>(text[i]);
  }
  return tokens;
}

std::vector<Merge> train(std::string_view text, int merge_count, std::vector<Token>* encoded) {
  if (merge_count < 0 || BYTE_TOKENS + merge_count > MAX_VOCAB_SIZE) {
    throw std::invalid_argument("bpe::train: merge_count fuera de rango");
  }
  const int vocab_size = BYTE_TOKENS + merge_count;
  std::vector<Token> tokens = bytes_to_tokens(text);
  std::size_t count = tokens.size();
  std::vector<std::uint32_t> counts;
  std::vector<Merge> merges;
  merges.reserve(static_cast<std::size_t>(merge_count));

  while (static_cast<int>(merges.size()) < merge_count) {
    count_pairs(tokens.data(), count, vocab_size, counts);
    const PairCount best = most_frequent_pair(counts, vocab_size);
    // Fusionar un par que aparece una sola vez gasta un token sin acortar nada mas.
    if (best.count < 2) {
      break;
    }
    const Token merged = static_cast<Token>(BYTE_TOKENS + merges.size());
    count = replace_pair(tokens.data(), count, best.pair, merged);
    merges.push_back(best.pair);
  }

  if (encoded != nullptr) {
    tokens.resize(count);
    *encoded = std::move(tokens);
  }
  return merges;
}

Tokenizer::Tokenizer(std::vector<Merge> merges) : merges_(std::move(merges)) {
  if (BYTE_TOKENS + merges_.size() > (1u << 16)) {
    throw std::invalid_argument("bpe::Tokenizer: los tokens no caben en 16 bits");
  }
  bytes_.reserve(BYTE_TOKENS + merges_.size());
  for (int byte = 0; byte < BYTE_TOKENS; ++byte) {
    bytes_.emplace_back(1, static_cast<char>(byte));
  }
  for (const Merge& merge : merges_) {
    const std::size_t existing = bytes_.size();
    if (merge.left >= existing || merge.right >= existing) {
      throw std::invalid_argument("bpe::Tokenizer: un merge usa un token que todavia no existe");
    }
    if (merge.left == END_OF_TEXT || merge.right == END_OF_TEXT) {
      throw std::invalid_argument("bpe::Tokenizer: un merge usa el fin de texto");
    }
    bytes_.push_back(bytes_[merge.left] + bytes_[merge.right]);
  }
}

const std::string& Tokenizer::bytes(Token token) const {
  if (token >= bytes_.size()) {
    throw std::out_of_range("bpe::Tokenizer: token fuera del vocabulario");
  }
  return bytes_[token];
}

std::vector<Token> Tokenizer::encode(std::string_view text) const {
  std::vector<Token> tokens = bytes_to_tokens(text);
  std::size_t count = tokens.size();
  // Los merges se aplican en el orden en que se aprendieron: uno posterior
  // puede necesitar el token que crea uno anterior, nunca al reves.
  for (std::size_t i = 0; i < merges_.size(); ++i) {
    count = replace_pair(tokens.data(), count, merges_[i], static_cast<Token>(BYTE_TOKENS + i));
  }
  tokens.resize(count);
  return tokens;
}

std::string Tokenizer::decode(const Token* tokens, std::size_t count) const {
  std::string text;
  for (std::size_t i = 0; i < count; ++i) {
    text += bytes(tokens[i]);
  }
  return text;
}

std::string Tokenizer::decode(const std::vector<Token>& tokens) const {
  return decode(tokens.data(), tokens.size());
}

std::string read_file(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    throw std::runtime_error("no se pudo abrir " + path);
  }
  std::ostringstream content;
  content << file.rdbuf();
  return content.str();
}

void write_file(const std::string& path, std::string_view bytes) {
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  file.close();
  if (!file) {
    throw std::runtime_error("no se pudo escribir " + path);
  }
}

void save_merges(const std::string& path, const std::vector<Merge>& merges) {
  std::string text = "bpe 1\n" + std::to_string(merges.size()) + "\n";
  for (const Merge& merge : merges) {
    text += std::to_string(merge.left) + " " + std::to_string(merge.right) + "\n";
  }
  write_file(path, text);
}

std::vector<Merge> load_merges(const std::string& path) {
  std::istringstream text(read_file(path));
  std::string magic;
  int version = 0;
  long count = -1;
  text >> magic >> version >> count;
  if (!text || magic != "bpe" || version != 1 || count < 0 || count > (1 << 16)) {
    throw std::runtime_error(path + " no es un archivo de merges");
  }
  std::vector<Merge> merges;
  merges.reserve(static_cast<std::size_t>(count));
  for (long i = 0; i < count; ++i) {
    long left = -1;
    long right = -1;
    text >> left >> right;
    if (!text || left < 0 || left >= (1 << 16) || right < 0 || right >= (1 << 16)) {
      throw std::runtime_error(path + ": el merge " + std::to_string(i) + " no es valido");
    }
    merges.push_back({static_cast<Token>(left), static_cast<Token>(right)});
  }
  std::string rest;
  if (text >> rest) {
    throw std::runtime_error(path + " tiene mas merges de los que declara");
  }
  return merges;
}

void save_tokens(const std::string& path, const std::vector<Token>& tokens) {
  std::string bytes(2 * tokens.size(), '\0');
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    bytes[2 * i] = static_cast<char>(tokens[i] & 0xff);
    bytes[2 * i + 1] = static_cast<char>(tokens[i] >> 8);
  }
  write_file(path, bytes);
}

std::vector<Token> load_tokens(const std::string& path) {
  const std::string bytes = read_file(path);
  if (bytes.size() % 2 != 0) {
    throw std::runtime_error(path + " no tiene una cantidad par de bytes");
  }
  std::vector<Token> tokens(bytes.size() / 2);
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    const unsigned low = static_cast<unsigned char>(bytes[2 * i]);
    const unsigned high = static_cast<unsigned char>(bytes[2 * i + 1]);
    tokens[i] = static_cast<Token>(low | (high << 8));
  }
  return tokens;
}

}
