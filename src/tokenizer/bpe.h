#pragma once

// Tokenizador BPE a nivel de bytes. El vocabulario son los 256 bytes, con su
// valor como ID, y un token nuevo por cada merge: el merge i crea el token
// 256 + i.
//
// Estas reglas fijan el resultado, para que cualquier otra implementacion (con
// hilos o en GPU) aprenda exactamente los mismos merges:
//  - Se cuentan todos los pares de tokens vecinos, tambien los que se solapan.
//  - Se fusiona el par mas frecuente; en un empate, el de menor (left, right).
//  - El par elegido se reemplaza de izquierda a derecha, sin solaparse.
//  - El byte 0 es el fin de texto: un par que lo contiene nunca se fusiona.
//  - El entrenamiento termina antes si ningun par aparece al menos dos veces.

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace bpe {

using Token = std::uint16_t;

constexpr int BYTE_TOKENS = 256;
constexpr Token END_OF_TEXT = 0;
// El conteo usa una tabla densa de vocabulario x vocabulario contadores: con
// 4096 tokens ya son 64 MB que se recorren en cada merge.
constexpr int MAX_VOCAB_SIZE = 4096;

struct Merge {
  Token left;
  Token right;
};

inline bool operator==(const Merge& a, const Merge& b) {
  return a.left == b.left && a.right == b.right;
}

inline bool operator!=(const Merge& a, const Merge& b) {
  return !(a == b);
}

struct PairCount {
  Merge pair;
  std::uint32_t count;
};

// Los tres pasos de un merge. Son publicos porque cada uno tiene despues su
// version con hilos y su kernel, y se prueban y se miden por separado.

// Deja en counts[left * vocab_size + right] cuantas veces `right` sigue a `left`.
// Todos los tokens tienen que ser menores que `vocab_size`.
void count_pairs(const Token* tokens,
                 std::size_t count,
                 int vocab_size,
                 std::vector<std::uint32_t>& counts);

// El par que toca fusionar. Su `count` es 0 si no hay ninguno.
PairCount most_frequent_pair(const std::vector<std::uint32_t>& counts, int vocab_size);

// Reemplaza cada `pair` por `merged`, cierra los huecos y devuelve la nueva longitud.
std::size_t replace_pair(Token* tokens, std::size_t count, Merge pair, Token merged);

std::vector<Token> bytes_to_tokens(std::string_view text);

// Aprende hasta `merge_count` merges de `text`. Si `encoded` no es nulo, deja
// ahi el texto codificado con esos merges.
std::vector<Merge> train(std::string_view text,
                         int merge_count,
                         std::vector<Token>* encoded = nullptr);

class Tokenizer {
 public:
  // Lanza std::invalid_argument si un merge usa un token que todavia no existe
  // o el fin de texto.
  explicit Tokenizer(std::vector<Merge> merges);

  int vocab_size() const {
    return static_cast<int>(bytes_.size());
  }

  const std::vector<Merge>& merges() const {
    return merges_;
  }

  // Los bytes que representa `token`. Lanza std::out_of_range si no existe.
  const std::string& bytes(Token token) const;

  std::vector<Token> encode(std::string_view text) const;
  std::string decode(const Token* tokens, std::size_t count) const;
  std::string decode(const std::vector<Token>& tokens) const;

 private:
  std::vector<Merge> merges_;
  std::vector<std::string> bytes_;
};

// Archivos. Todas lanzan std::runtime_error si el archivo no se puede abrir o
// no tiene el formato esperado.

std::string read_file(const std::string& path);
void write_file(const std::string& path, std::string_view bytes);

// Los merges, como texto: una linea "bpe 1", otra con la cantidad y despues un
// "left right" por merge.
void save_merges(const std::string& path, const std::vector<Merge>& merges);
std::vector<Merge> load_merges(const std::string& path);

// Tokens como uint16 little-endian sin cabecera, el formato que lee
// reference/train.py.
void save_tokens(const std::string& path, const std::vector<Token>& tokens);
std::vector<Token> load_tokens(const std::string& path);

}
