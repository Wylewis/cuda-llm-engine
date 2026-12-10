#include <cstdint>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "expect.h"
#include "src/tokenizer/bpe.h"

namespace {

using bpe::Merge;
using bpe::Token;

const std::string SAMPLE =
    "the cat sat on the mat. the cat ate the rat. the rat sat on the cat. "
    "that is that, and this is this. the cat and the rat and the mat.";

template <class Exception, class Action>
bool throws(Action&& action) {
  try {
    action();
  } catch (const Exception&) {
    return true;
  }
  return false;
}

std::vector<std::uint32_t> count(const std::vector<Token>& tokens, int vocab_size) {
  std::vector<std::uint32_t> counts;
  bpe::count_pairs(tokens.data(), tokens.size(), vocab_size, counts);
  return counts;
}

std::vector<Token> replace(std::vector<Token> tokens, Merge pair, Token merged) {
  tokens.resize(bpe::replace_pair(tokens.data(), tokens.size(), pair, merged));
  return tokens;
}

// El mismo algoritmo escrito de la forma mas directa posible, sin tabla densa
// ni compactacion en el lugar: contra el se compara el entrenamiento.
std::vector<Merge> reference_train(const std::string& text,
                                   int merge_count,
                                   std::vector<Token>& tokens) {
  tokens = bpe::bytes_to_tokens(text);
  std::vector<Merge> merges;
  while (static_cast<int>(merges.size()) < merge_count) {
    std::map<std::pair<Token, Token>, int> counts;
    for (std::size_t i = 0; i + 1 < tokens.size(); ++i) {
      if (tokens[i] != bpe::END_OF_TEXT && tokens[i + 1] != bpe::END_OF_TEXT) {
        ++counts[{tokens[i], tokens[i + 1]}];
      }
    }
    std::pair<Token, Token> best{0, 0};
    int best_count = 0;
    // std::map recorre los pares de menor a mayor.
    for (const auto& [pair, occurrences] : counts) {
      if (occurrences > best_count) {
        best = pair;
        best_count = occurrences;
      }
    }
    if (best_count < 2) {
      break;
    }
    const Token merged = static_cast<Token>(bpe::BYTE_TOKENS + merges.size());
    std::vector<Token> next;
    for (std::size_t i = 0; i < tokens.size();) {
      if (i + 1 < tokens.size() && tokens[i] == best.first && tokens[i + 1] == best.second) {
        next.push_back(merged);
        i += 2;
      } else {
        next.push_back(tokens[i]);
        i += 1;
      }
    }
    tokens = std::move(next);
    merges.push_back({best.first, best.second});
  }
  return merges;
}

// Generador congruencial: da los mismos textos en cualquier maquina.
struct Random {
  std::uint32_t state;

  std::uint32_t next(std::uint32_t bound) {
    state = state * 1664525u + 1013904223u;
    return (state >> 8) % bound;
  }
};

void test_count_pairs() {
  const std::vector<std::uint32_t> counts = count({'a', 'b', 'a', 'b'}, 256);
  EXPECT_TRUE(counts.size() == 256u * 256u);
  EXPECT_TRUE(counts['a' * 256 + 'b'] == 2);
  EXPECT_TRUE(counts['b' * 256 + 'a'] == 1);
  EXPECT_TRUE(counts['a' * 256 + 'a'] == 0);

  // Los pares que se solapan se cuentan todos.
  EXPECT_TRUE(count({'a', 'a', 'a'}, 256)['a' * 256 + 'a'] == 2);

  // La tabla se pone en cero en cada llamada, y uno o ningun token no forman pares.
  std::vector<std::uint32_t> reused = counts;
  const std::vector<Token> one = {'a'};
  bpe::count_pairs(one.data(), one.size(), 256, reused);
  bool all_zero = true;
  for (const std::uint32_t value : reused) {
    all_zero = all_zero && value == 0;
  }
  EXPECT_TRUE(all_zero);
  bpe::count_pairs(nullptr, 0, 256, reused);
  EXPECT_TRUE(reused.size() == 256u * 256u);

  // El ancho de la tabla es el vocabulario que se le pasa.
  const std::vector<std::uint32_t> wide = count({300, 7, 300, 7}, 512);
  EXPECT_TRUE(wide.size() == 512u * 512u);
  EXPECT_TRUE(wide[300 * 512 + 7] == 2);
  EXPECT_TRUE(wide[7 * 512 + 300] == 1);
}

void test_most_frequent_pair() {
  const bpe::PairCount best = bpe::most_frequent_pair(count({'x', 'y', 'x', 'y', 'q'}, 256), 256);
  EXPECT_TRUE((best.pair == Merge{'x', 'y'}));
  EXPECT_TRUE(best.count == 2);

  // En un empate gana el par menor: primero por `left`, despues por `right`.
  const bpe::PairCount tie =
      bpe::most_frequent_pair(count({'c', 'd', 'c', 'd', '-', 'a', 'z', 'a', 'z'}, 256), 256);
  EXPECT_TRUE((tie.pair == Merge{'a', 'z'}));
  EXPECT_TRUE(tie.count == 2);
  const bpe::PairCount same_left =
      bpe::most_frequent_pair(count({'a', 'z', 'a', 'z', '-', 'a', 'b', 'a', 'b'}, 256), 256);
  EXPECT_TRUE((same_left.pair == Merge{'a', 'b'}));

  // Un par con el fin de texto no se elige aunque sea el mas frecuente.
  const std::vector<Token> ended = {'x', 0, 'x', 0, 'x', 0, 'a', 'b', 'a', 'b'};
  const bpe::PairCount skipped = bpe::most_frequent_pair(count(ended, 256), 256);
  EXPECT_TRUE((skipped.pair == Merge{'a', 'b'}));
  EXPECT_TRUE(skipped.count == 2);

  EXPECT_TRUE(bpe::most_frequent_pair(count({}, 256), 256).count == 0);
  EXPECT_TRUE(bpe::most_frequent_pair(count({'x', 0, 0, 'x'}, 256), 256).count == 0);
}

void test_replace_pair() {
  const Merge pair{'a', 'b'};
  EXPECT_TRUE((replace({'a', 'b', 'c', 'a', 'b'}, pair, 256) == std::vector<Token>{256, 'c', 256}));
  EXPECT_TRUE((replace({'c', 'a', 'b', 'c'}, pair, 256) == std::vector<Token>{'c', 256, 'c'}));
  EXPECT_TRUE((replace({'b', 'a', 'c'}, pair, 256) == std::vector<Token>{'b', 'a', 'c'}));
  EXPECT_TRUE((replace({'a'}, pair, 256) == std::vector<Token>{'a'}));
  EXPECT_TRUE(replace({}, pair, 256).empty());

  // Un par de tokens iguales se reemplaza de izquierda a derecha, sin solaparse.
  const Merge twin{'a', 'a'};
  EXPECT_TRUE((replace({'a', 'a', 'a'}, twin, 256) == std::vector<Token>{256, 'a'}));
  EXPECT_TRUE((replace({'a', 'a', 'a', 'a'}, twin, 256) == std::vector<Token>{256, 256}));
  EXPECT_TRUE((replace({'a', 'a', 'a', 'b', 'a', 'a'}, twin, 256) ==
               std::vector<Token>{256, 'a', 'b', 256}));
}

void test_train_known_example() {
  // aaabdaaabac: (a,a) aparece 4 veces. Despues empatan (256,a) y (a,b) con 2
  // y gana (a,b) por ser menor. Al final (256,257) aparece 2 veces.
  std::vector<Token> encoded;
  const std::vector<Merge> merges = bpe::train("aaabdaaabac", 10, &encoded);

  EXPECT_TRUE(merges.size() == 3);
  EXPECT_TRUE(merges.size() == 3 && (merges[0] == Merge{'a', 'a'}));
  EXPECT_TRUE(merges.size() == 3 && (merges[1] == Merge{'a', 'b'}));
  EXPECT_TRUE(merges.size() == 3 && (merges[2] == Merge{256, 257}));
  EXPECT_TRUE((encoded == std::vector<Token>{258, 'd', 258, 'a', 'c'}));

  // Pedir menos merges da el principio de la misma lista.
  const std::vector<Merge> two = bpe::train("aaabdaaabac", 2, &encoded);
  EXPECT_TRUE(two.size() == 2 && two[0] == merges[0] && two[1] == merges[1]);
  EXPECT_TRUE((encoded == std::vector<Token>{256, 257, 'd', 256, 257, 'a', 'c'}));
}

void test_train_stops_early() {
  std::vector<Token> encoded;
  EXPECT_TRUE(bpe::train("abc", 5, &encoded).empty());
  EXPECT_TRUE((encoded == std::vector<Token>{'a', 'b', 'c'}));
  EXPECT_TRUE(bpe::train("", 5, &encoded).empty());
  EXPECT_TRUE(encoded.empty());
  EXPECT_TRUE(bpe::train("abababab", 0, &encoded).empty());
  EXPECT_TRUE(encoded.size() == 8);

  EXPECT_TRUE(throws<std::invalid_argument>([] {
    bpe::train("abab", -1);
  }));
  EXPECT_TRUE(throws<std::invalid_argument>([] {
    bpe::train("abab", bpe::MAX_VOCAB_SIZE - bpe::BYTE_TOKENS + 1);
  }));
}

void test_end_of_text_is_never_merged() {
  // (b, fin) aparece 3 veces y (fin, a) 2, pero solo (a,b) se puede fusionar.
  const std::string text("ab\0ab\0ab\0", 9);
  std::vector<Token> encoded;
  const std::vector<Merge> merges = bpe::train(text, 10, &encoded);

  EXPECT_TRUE(merges.size() == 1 && (merges[0] == Merge{'a', 'b'}));
  EXPECT_TRUE((encoded == std::vector<Token>{256, 0, 256, 0, 256, 0}));

  // Ningun merge aprendido de un texto con finales los contiene ni los cruza.
  std::vector<std::string> parts;
  std::string stories;
  for (std::size_t i = 0; i < 20; ++i) {
    parts.push_back(SAMPLE.substr(3 * i));
    stories += parts.back();
    stories += '\0';
  }
  const bpe::Tokenizer tokenizer(bpe::train(stories, 30));
  EXPECT_TRUE(tokenizer.merges().size() == 30);
  bool clean = true;
  for (int token = bpe::BYTE_TOKENS; token < tokenizer.vocab_size(); ++token) {
    clean = clean && tokenizer.bytes(static_cast<Token>(token)).find('\0') == std::string::npos;
  }
  EXPECT_TRUE(clean);
  int ends = 0;
  for (const Token token : tokenizer.encode(stories)) {
    ends += token == bpe::END_OF_TEXT ? 1 : 0;
  }
  EXPECT_TRUE(ends == 20);

  // Por eso codificar cuento por cuento da lo mismo que codificar todo junto.
  std::vector<Token> piecewise;
  for (const std::string& part : parts) {
    const std::vector<Token> story = tokenizer.encode(part);
    piecewise.insert(piecewise.end(), story.begin(), story.end());
    piecewise.push_back(bpe::END_OF_TEXT);
  }
  EXPECT_TRUE(piecewise == tokenizer.encode(stories));
}

void test_train_matches_reference() {
  Random random{2026};
  int compared = 0;
  bool merges_match = true;
  bool encoded_match = true;
  bool encode_matches_training = true;
  bool round_trips = true;
  for (int trial = 0; trial < 200; ++trial) {
    // Alfabetos chicos, para que haya muchos empates y corridas de un mismo
    // byte, y de vez en cuando un fin de texto.
    const std::uint32_t alphabet = 2 + random.next(5);
    const std::uint32_t length = random.next(300);
    std::string text;
    for (std::uint32_t i = 0; i < length; ++i) {
      text += random.next(12) == 0 ? '\0' : static_cast<char>('a' + random.next(alphabet));
    }
    const int merge_count = static_cast<int>(random.next(40));

    std::vector<Token> encoded;
    const std::vector<Merge> merges = bpe::train(text, merge_count, &encoded);
    std::vector<Token> reference_encoded;
    const std::vector<Merge> reference = reference_train(text, merge_count, reference_encoded);

    merges_match = merges_match && merges == reference;
    encoded_match = encoded_match && encoded == reference_encoded;
    const bpe::Tokenizer tokenizer(merges);
    encode_matches_training = encode_matches_training && tokenizer.encode(text) == encoded;
    round_trips = round_trips && tokenizer.decode(encoded) == text;
    compared += static_cast<int>(merges.size());
  }
  EXPECT_TRUE(merges_match);
  EXPECT_TRUE(encoded_match);
  // Codificar el texto de entrenamiento da lo mismo que dejo el entrenamiento.
  EXPECT_TRUE(encode_matches_training);
  EXPECT_TRUE(round_trips);
  // Si los textos casi no dieran merges, la comparacion no probaria nada.
  EXPECT_TRUE(compared > 2000);
}

void test_round_trip() {
  const bpe::Tokenizer tokenizer(bpe::train(SAMPLE, 15));
  EXPECT_TRUE(tokenizer.merges().size() == 15);
  EXPECT_TRUE(tokenizer.vocab_size() == 271);

  const std::vector<Token> encoded = tokenizer.encode(SAMPLE);
  EXPECT_TRUE(encoded.size() < SAMPLE.size() / 2);
  EXPECT_TRUE(tokenizer.decode(encoded) == SAMPLE);

  // Texto que no estuvo en el entrenamiento, con bytes que tampoco estuvieron.
  const std::string unseen =
      "the dog sat on the log.\n\tUTF-8: \xc3\xb1, \xe2\x80\x9c\xe2\x82\xac\xe2\x80\x9d";
  EXPECT_TRUE(tokenizer.decode(tokenizer.encode(unseen)) == unseen);

  std::string every_byte;
  for (int repeat = 0; repeat < 2; ++repeat) {
    for (int byte = 0; byte < 256; ++byte) {
      every_byte += static_cast<char>(byte);
    }
  }
  EXPECT_TRUE(tokenizer.decode(tokenizer.encode(every_byte)) == every_byte);

  EXPECT_TRUE(tokenizer.encode("").empty());
  EXPECT_TRUE(tokenizer.decode(std::vector<Token>{}).empty());

  // Sin merges, cada byte es su propio token.
  const bpe::Tokenizer bytes_only({});
  EXPECT_TRUE(bytes_only.vocab_size() == 256);
  EXPECT_TRUE((bytes_only.encode("a\xff") == std::vector<Token>{'a', 255}));
}

void test_tokenizer_vocabulary() {
  const bpe::Tokenizer tokenizer({{'a', 'b'}, {256, 'c'}, {257, 257}});
  EXPECT_TRUE(tokenizer.vocab_size() == 259);
  EXPECT_TRUE(tokenizer.bytes('a') == "a");
  EXPECT_TRUE(tokenizer.bytes(256) == "ab");
  EXPECT_TRUE(tokenizer.bytes(257) == "abc");
  EXPECT_TRUE(tokenizer.bytes(258) == "abcabc");
  EXPECT_TRUE(tokenizer.bytes(bpe::END_OF_TEXT) == std::string(1, '\0'));
  EXPECT_TRUE((tokenizer.encode("abcabcab") == std::vector<Token>{258, 256}));
  EXPECT_TRUE(tokenizer.decode({258, 256, 'x'}) == "abcabcabx");

  EXPECT_TRUE(throws<std::out_of_range>([&] {
    tokenizer.bytes(259);
  }));
  EXPECT_TRUE(throws<std::out_of_range>([&] {
    tokenizer.decode({'a', 259});
  }));

  // Un merge solo puede usar tokens que ya existen, y nunca el fin de texto.
  EXPECT_TRUE(throws<std::invalid_argument>([] {
    bpe::Tokenizer({{'a', 256}});
  }));
  EXPECT_TRUE(throws<std::invalid_argument>([] {
    bpe::Tokenizer({{'a', 'b'}, {258, 'c'}});
  }));
  EXPECT_TRUE(throws<std::invalid_argument>([] {
    bpe::Tokenizer({{'a', bpe::END_OF_TEXT}});
  }));
  EXPECT_TRUE(throws<std::invalid_argument>([] {
    bpe::Tokenizer({{bpe::END_OF_TEXT, 'a'}});
  }));
}

void test_files() {
  const std::string merges_path = "bpe_test_merges.txt";
  const std::string tokens_path = "bpe_test_tokens.bin";

  const std::vector<Merge> merges = bpe::train(SAMPLE, 15);
  EXPECT_TRUE(merges.size() == 15);
  bpe::save_merges(merges_path, merges);
  EXPECT_TRUE(bpe::load_merges(merges_path) == merges);
  EXPECT_TRUE(bpe::read_file(merges_path).rfind("bpe 1\n15\n", 0) == 0);
  bpe::save_merges(merges_path, {});
  EXPECT_TRUE(bpe::load_merges(merges_path).empty());

  for (const char* bad : {"",
                          "otro 1\n0\n",
                          "bpe 2\n0\n",
                          "bpe 1\n2\n97 98\n",
                          "bpe 1\n1\n97 x\n",
                          "bpe 1\n1\n97 70000\n",
                          "bpe 1\n1\n97 98\n99 100\n",
                          "bpe 1\n-1\n"}) {
    bpe::write_file(merges_path, bad);
    EXPECT_TRUE(throws<std::runtime_error>([&] {
      bpe::load_merges(merges_path);
    }));
  }

  // uint16 little-endian: el byte bajo va primero.
  const std::vector<Token> tokens = {0x0102, 0, 1023, 0xffff};
  bpe::save_tokens(tokens_path, tokens);
  EXPECT_TRUE(bpe::read_file(tokens_path) == std::string("\x02\x01\x00\x00\xff\x03\xff\xff", 8));
  EXPECT_TRUE(bpe::load_tokens(tokens_path) == tokens);
  bpe::save_tokens(tokens_path, {});
  EXPECT_TRUE(bpe::load_tokens(tokens_path).empty());
  bpe::write_file(tokens_path, "abc");
  EXPECT_TRUE(throws<std::runtime_error>([&] {
    bpe::load_tokens(tokens_path);
  }));

  EXPECT_TRUE(throws<std::runtime_error>([] {
    bpe::read_file("bpe_test_no_existe.txt");
  }));
  EXPECT_TRUE(throws<std::runtime_error>([] {
    bpe::load_merges("bpe_test_no_existe.txt");
  }));
  EXPECT_TRUE(throws<std::runtime_error>([] {
    bpe::write_file("bpe_test_no_existe/archivo.txt", "x");
  }));

  std::remove(merges_path.c_str());
  std::remove(tokens_path.c_str());
}

}

int main() {
  test_count_pairs();
  test_most_frequent_pair();
  test_replace_pair();
  test_train_known_example();
  test_train_stops_early();
  test_end_of_text_is_never_merged();
  test_train_matches_reference();
  test_round_trip();
  test_tokenizer_vocabulary();
  test_files();
  return test::finish("bpe_test");
}
