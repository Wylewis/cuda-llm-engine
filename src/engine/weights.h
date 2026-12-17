#pragma once

// Los pesos del modelo. El archivo lo escribe third_party/reference/export.py y
// su formato esta en WEIGHT_ORDER_DOC, en third_party/reference/model.py: una
// cabecera con la configuracion y despues todos los tensores en FP32, por
// filas, uno tras otro.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace engine {

struct Config {
  int vocab_size = 0;
  int d_model = 0;
  int n_layers = 0;
  int n_heads = 0;
  int context = 0;
  int conv_width = 0;
  int window = 0;  // 0: cada posicion atiende a todas las anteriores

  int head_dim() const {
    return d_model / n_heads;
  }
};

inline bool operator==(const Config& a, const Config& b) {
  return a.vocab_size == b.vocab_size && a.d_model == b.d_model && a.n_layers == b.n_layers &&
         a.n_heads == b.n_heads && a.context == b.context && a.conv_width == b.conv_width &&
         a.window == b.window;
}

// Los tensores de una capa. nn.Linear guarda su matriz como [salida x entrada].
struct LayerWeights {
  const float* ln1_weight;   // [d_model]
  const float* ln1_bias;     // [d_model]
  const float* conv_weight;  // [d_model x conv_width]
  const float* conv_bias;    // [d_model]
  const float* ln2_weight;   // [d_model]
  const float* ln2_bias;     // [d_model]
  const float* qkv_weight;   // [3 d_model x d_model]: las filas de q, las de k y las de v
  const float* qkv_bias;     // [3 d_model]
  const float* proj_weight;  // [d_model x d_model]
  const float* proj_bias;    // [d_model]
  const float* ln3_weight;   // [d_model]
  const float* ln3_bias;     // [d_model]
  const float* fc1_weight;   // [4 d_model x d_model]
  const float* fc1_bias;     // [4 d_model]
  const float* fc2_weight;   // [d_model x 4 d_model]
  const float* fc2_bias;     // [d_model]
};

class Weights {
 public:
  // Lanza std::runtime_error si el archivo no se puede abrir o no es un archivo
  // de pesos valido.
  static Weights load(const std::string& path);

  // `values` son todos los tensores en el orden del archivo. Lanza
  // std::invalid_argument si la configuracion no es valida o si la cantidad de
  // valores no es la de esa configuracion.
  Weights(const Config& config, std::vector<float> values);

  // Los punteros apuntan al buffer propio: se puede mover, no copiar.
  Weights(Weights&&) = default;
  Weights& operator=(Weights&&) = default;
  Weights(const Weights&) = delete;
  Weights& operator=(const Weights&) = delete;

  // Cuantos numeros tiene un modelo con esa configuracion.
  static std::size_t parameter_count(const Config& config);

  // Los mismos pesos con otra ventana de atencion. La ventana no cambia los
  // tensores, solo cuantas claves mira cada posicion: sirve para medir su
  // efecto sobre un mismo modelo.
  Weights with_window(int window) const;

  const Config& config() const {
    return config_;
  }

  const float* tok_emb() const {  // [vocab_size x d_model]
    return tok_emb_;
  }

  const float* pos_emb() const {  // [context x d_model]
    return pos_emb_;
  }

  const LayerWeights& layer(int index) const {
    return layers_[static_cast<std::size_t>(index)];
  }

  const float* ln_f_weight() const {  // [d_model]
    return ln_f_weight_;
  }

  const float* ln_f_bias() const {  // [d_model]
    return ln_f_bias_;
  }

 private:
  Config config_;
  std::vector<float> values_;
  const float* tok_emb_ = nullptr;
  const float* pos_emb_ = nullptr;
  std::vector<LayerWeights> layers_;
  const float* ln_f_weight_ = nullptr;
  const float* ln_f_bias_ = nullptr;
};

// Pesos al azar, siempre los mismos para la misma semilla. No son un modelo
// entrenado: sirven para probar y para medir sin depender de un archivo.
Weights random_weights(const Config& config, std::uint32_t seed);

// Un modelo sin entrenar, con los pesos del tamano que les da PyTorch al
// crearlo: LayerNorm neutro, sesgos en cero y desvio de 0.02 en las matrices.
// Es para medir los modelos grandes: con los de random_weights sus puntajes de
// atencion serian enormes, y el softmax daria numeros denormales, que la CPU
// multiplica mucho mas despacio.
Weights untrained_weights(const Config& config, std::uint32_t seed);

}
