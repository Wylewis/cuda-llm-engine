#pragma once

// Un lector de JSON para las pruebas, que leen reference.json: objetos,
// arreglos, numeros, cadenas y true, false y null. De los escapes de una cadena
// solo entiende los de un caracter; \uXXXX no hace falta en esos archivos.

#include <cctype>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace test {

struct Json {
  enum class Type { Null, Bool, Number, String, Array, Object };

  Type type = Type::Null;
  bool boolean = false;
  double number = 0.0;
  std::string string;
  std::vector<Json> items;
  std::vector<std::pair<std::string, Json>> members;

  const Json& at(const std::string& key) const {
    for (const auto& member : members) {
      if (member.first == key) {
        return member.second;
      }
    }
    throw std::runtime_error("el JSON no tiene la clave " + key);
  }

  const Json& at(std::size_t index) const {
    if (type != Type::Array || index >= items.size()) {
      throw std::runtime_error("el JSON no tiene el elemento " + std::to_string(index));
    }
    return items[index];
  }

  std::size_t size() const {
    return type == Type::Object ? members.size() : items.size();
  }
};

class JsonParser {
 public:
  explicit JsonParser(const std::string& text) : text_(text) {
  }

  Json parse() {
    Json value = parse_value();
    skip_spaces();
    if (pos_ != text_.size()) {
      fail("sobra texto despues del valor");
    }
    return value;
  }

 private:
  [[noreturn]] void fail(const std::string& what) const {
    throw std::runtime_error("JSON invalido en el byte " + std::to_string(pos_) + ": " + what);
  }

  void skip_spaces() {
    while (pos_ < text_.size() && std::isspace(static_cast<unsigned char>(text_[pos_]))) {
      ++pos_;
    }
  }

  char peek() {
    skip_spaces();
    if (pos_ >= text_.size()) {
      fail("el texto termina antes de tiempo");
    }
    return text_[pos_];
  }

  void expect(char character) {
    if (peek() != character) {
      fail(std::string("se esperaba '") + character + "'");
    }
    ++pos_;
  }

  bool consume(const char* word) {
    const std::size_t length = std::char_traits<char>::length(word);
    if (text_.compare(pos_, length, word) != 0) {
      return false;
    }
    pos_ += length;
    return true;
  }

  Json parse_value() {
    Json value;
    const char first = peek();
    if (first == '{') {
      value.type = Json::Type::Object;
      ++pos_;
      while (peek() != '}') {
        if (!value.members.empty()) {
          expect(',');
        }
        std::string key = parse_string();
        expect(':');
        value.members.emplace_back(std::move(key), parse_value());
      }
      ++pos_;
    } else if (first == '[') {
      value.type = Json::Type::Array;
      ++pos_;
      while (peek() != ']') {
        if (!value.items.empty()) {
          expect(',');
        }
        value.items.push_back(parse_value());
      }
      ++pos_;
    } else if (first == '"') {
      value.type = Json::Type::String;
      value.string = parse_string();
    } else if (consume("true")) {
      value.type = Json::Type::Bool;
      value.boolean = true;
    } else if (consume("false")) {
      value.type = Json::Type::Bool;
    } else if (consume("null")) {
      value.type = Json::Type::Null;
    } else {
      value.type = Json::Type::Number;
      const char* begin = text_.c_str() + pos_;
      char* end = nullptr;
      value.number = std::strtod(begin, &end);
      if (end == begin) {
        fail("se esperaba un valor");
      }
      pos_ += static_cast<std::size_t>(end - begin);
    }
    return value;
  }

  std::string parse_string() {
    expect('"');
    std::string result;
    while (pos_ < text_.size() && text_[pos_] != '"') {
      char character = text_[pos_++];
      if (character == '\\') {
        if (pos_ >= text_.size()) {
          fail("escape sin terminar");
        }
        const char escaped = text_[pos_++];
        switch (escaped) {
          case 'n':
            character = '\n';
            break;
          case 't':
            character = '\t';
            break;
          case 'r':
            character = '\r';
            break;
          case '"':
          case '\\':
          case '/':
            character = escaped;
            break;
          default:
            fail("escape que este lector no entiende");
        }
      }
      result += character;
    }
    if (pos_ >= text_.size()) {
      fail("cadena sin cerrar");
    }
    ++pos_;
    return result;
  }

  const std::string& text_;
  std::size_t pos_ = 0;
};

inline Json parse_json(const std::string& text) {
  return JsonParser(text).parse();
}

inline Json read_json(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    throw std::runtime_error("no se pudo abrir " + path);
  }
  std::ostringstream text;
  text << file.rdbuf();
  return parse_json(text.str());
}

}
