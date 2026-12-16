// Cada kernel de GPU contra su version de CPU.
//
// En la emulacion un kernel es el mismo calculo que la version de CPU,
// compilado con las mismas opciones: tiene que dar los mismos bits. Asi se
// comprueba que hace las mismas operaciones y en el mismo orden.
//
// En la GPU eso no se puede exigir. nvcc funde cada multiplicacion con la suma
// que le sigue en una sola instruccion (FMA), que redondea una vez en lugar de
// dos, y erff es otra implementacion que la de la CPU. Ahi cada salida puede
// apartarse de la de CPU hasta una tolerancia que se calcula para ella, a
// partir de cuantos redondeos distintos caben en su cuenta. Las operaciones
// que solo suman dos numeros no tienen nada que fundir: se exigen identicas
// tambien en la GPU.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

#include "cuda_compat.h"
#include "expect.h"
#include "src/engine/cpu_kernels.h"
#include "src/engine/gpu_buffer.h"
#include "src/engine/gpu_kernels.h"

namespace {

namespace cpu = engine::cpu;
namespace gpu = engine::gpu;
using gpu::Buffer;

// El error relativo maximo de redondear una operacion en float: 2^-24.
constexpr double ROUNDING = 5.9604644775390625e-8;

// Cota del error relativo que acumulan n redondeos seguidos (Higham,
// "Accuracy and Stability of Numerical Algorithms", lema 3.1).
double accumulated(int n) {
  return n * ROUNDING / (1.0 - n * ROUNDING);
}

// Lo peor que se vio en un kernel, para informarlo al final.
struct Worst {
  const char* kernel;
  std::size_t compared = 0;
  double error = 0.0;  // la mayor diferencia con la CPU
  double share = 0.0;  // la mayor diferencia como parte de su tolerancia
};

Worst worst_embed{"embed"};
Worst worst_layer_norm{"layer_norm"};
Worst worst_linear{"linear"};
Worst worst_gelu{"gelu"};
Worst worst_add{"add"};
Worst worst_causal_conv{"causal_conv"};
Worst worst_history{"shift_hist"};
Worst worst_store{"store_kv"};
Worst worst_attention{"attention"};

// Compara una salida con la de CPU. Con tolerancia 0 tiene que ser identica
// tambien en la GPU.
bool same(Worst& worst, float actual, float expected, double tolerance) {
  const double error = std::fabs(static_cast<double>(actual) - static_cast<double>(expected));
  ++worst.compared;
  worst.error = std::max(worst.error, error);
  if (tolerance > 0.0) {
    worst.share = std::max(worst.share, error / tolerance);
  }
  const bool identical = BY_BACKEND(tolerance == 0.0, true);
  return identical ? actual == expected : error <= tolerance;
}

// Valores entre -1 y 1, siempre los mismos.
std::vector<float> pseudo_random(std::size_t count, std::uint32_t seed) {
  std::vector<float> values(count);
  std::uint32_t state = seed;
  for (float& value : values) {
    state = state * 1664525u + 1013904223u;
    value = static_cast<float>(state >> 8) / 8388608.0f - 1.0f;
  }
  return values;
}

Buffer<float> on_device(const std::vector<float>& values) {
  return Buffer<float>(values.data(), values.size());
}

template <class Exception, class Action>
bool throws(Action&& action) {
  try {
    action();
  } catch (const Exception&) {
    return true;
  }
  return false;
}

constexpr float UNTOUCHED = 99.f;
// Mas que un bloque: alcanza a todos los hilos de sobra del ultimo.
constexpr std::size_t MARGIN = 300;

// Un arreglo en la GPU donde un kernel deja su salida, seguido de un margen
// que nadie tiene que tocar.
class Output {
 public:
  explicit Output(std::size_t count) : Output(std::vector<float>(count, UNTOUCHED)) {
  }

  // Empieza con `initial`, para los kernels que trabajan en el lugar.
  explicit Output(std::vector<float> initial) : count_(initial.size()), host_(std::move(initial)) {
    host_.resize(count_ + MARGIN, UNTOUCHED);
    device_ = on_device(host_);
  }

  float* data() const {
    return device_.data();
  }

  // Baja el arreglo de la GPU. Falso si el kernel escribio en el margen.
  bool fetch() {
    device_.download(host_.data(), host_.size());
    return std::all_of(
        host_.begin() + static_cast<std::ptrdiff_t>(count_), host_.end(), [](float value) {
          return value == UNTOUCHED;
        });
  }

  float operator[](std::size_t index) const {
    return host_[index];
  }

 private:
  std::size_t count_;
  std::vector<float> host_;
  Buffer<float> device_;
};

void test_embed() {
  struct Case {
    int rows;
    int width;
    int first_pos;
  };

  constexpr int VOCAB = 23;
  std::uint32_t seed = 1000;
  // 9 x 33 y 40 x 16 pasan de un bloque y no lo completan.
  for (const Case& c :
       {Case{1, 1, 0}, Case{1, 16, 5}, Case{3, 7, 0}, Case{9, 33, 2}, Case{40, 16, 0}}) {
    const std::size_t size = static_cast<std::size_t>(c.rows * c.width);
    const std::vector<float> tok_emb =
        pseudo_random(static_cast<std::size_t>(VOCAB * c.width), ++seed);
    const std::vector<float> pos_emb =
        pseudo_random(static_cast<std::size_t>((c.first_pos + c.rows) * c.width), ++seed);
    std::vector<std::uint16_t> tokens(static_cast<std::size_t>(c.rows));
    for (int r = 0; r < c.rows; ++r) {
      // Pasa por el primer token del vocabulario y por el ultimo.
      tokens[static_cast<std::size_t>(r)] = static_cast<std::uint16_t>((VOCAB - 1 + 5 * r) % VOCAB);
    }
    std::vector<float> expected(size);
    cpu::embed(tokens.data(),
               c.first_pos,
               tok_emb.data(),
               pos_emb.data(),
               expected.data(),
               c.rows,
               c.width);

    const Buffer<std::uint16_t> device_tokens(tokens.data(), tokens.size());
    const Buffer<float> device_tok_emb = on_device(tok_emb);
    const Buffer<float> device_pos_emb = on_device(pos_emb);
    Output out(size);
    gpu::embed(device_tokens.data(),
               c.first_pos,
               device_tok_emb.data(),
               device_pos_emb.data(),
               out.data(),
               c.rows,
               c.width);
    EXPECT_TRUE(out.fetch());
    bool matches = true;
    for (std::size_t i = 0; i < size; ++i) {
      // Una sola suma por elemento: identico tambien en la GPU.
      matches = same(worst_embed, out[i], expected[i], 0.0) && matches;
    }
    EXPECT_TRUE(matches);
  }
}

void test_layer_norm() {
  std::uint32_t seed = 2000;
  for (const int width : {1, 5, 16, 64}) {
    // 300 filas son 300 hilos: mas de un bloque.
    for (const int rows : {1, 2, 9, 300}) {
      const std::size_t size = static_cast<std::size_t>(rows * width);
      std::vector<float> x = pseudo_random(size, ++seed);
      if (rows > 1) {
        // Una fila constante: su varianza es cero y la salida es el bias.
        std::fill(x.end() - width, x.end(), 0.75f);
      }
      const std::vector<float> weight = pseudo_random(static_cast<std::size_t>(width), ++seed);
      const std::vector<float> bias = pseudo_random(static_cast<std::size_t>(width), ++seed);
      std::vector<float> expected(size);
      cpu::layer_norm(x.data(), weight.data(), bias.data(), expected.data(), rows, width);

      const Buffer<float> device_x = on_device(x);
      const Buffer<float> device_weight = on_device(weight);
      const Buffer<float> device_bias = on_device(bias);
      Output out(size);
      gpu::layer_norm(
          device_x.data(), device_weight.data(), device_bias.data(), out.data(), rows, width);
      EXPECT_TRUE(out.fetch());
      bool matches = true;
      for (std::size_t i = 0; i < size; ++i) {
        // La media y los valores centrados salen solo de sumas y son iguales en
        // los dos lados. La suma de cuadrados es un producto escalar de `width`
        // terminos, con FMA en la GPU: de ahi el factor `width`. Los 9 restantes
        // son la division, la raiz, la inversa y los productos que siguen, y la
        // ultima multiplicacion, que la GPU funde con la suma del bias. Todo eso
        // escala al producto, que es la salida menos el bias.
        const double product =
            std::fabs(static_cast<double>(expected[i]) -
                      static_cast<double>(bias[i % static_cast<std::size_t>(width)]));
        const double tolerance =
            accumulated(width + 9) * (product + std::fabs(static_cast<double>(expected[i])));
        matches = same(worst_layer_norm, out[i], expected[i], tolerance) && matches;
      }
      EXPECT_TRUE(matches);
    }
  }
}

void test_linear() {
  std::uint32_t seed = 3000;
  for (const int in : {1, 8, 33}) {
    for (const int out : {1, 17, 64}) {
      // 9 x 64 pasa de un bloque y no lo completa.
      for (const int rows : {1, 3, 9}) {
        const std::size_t size = static_cast<std::size_t>(rows * out);
        const std::vector<float> x = pseudo_random(static_cast<std::size_t>(rows * in), ++seed);
        const std::vector<float> weight = pseudo_random(static_cast<std::size_t>(out * in), ++seed);
        const std::vector<float> bias = pseudo_random(static_cast<std::size_t>(out), ++seed);
        const Buffer<float> device_x = on_device(x);
        const Buffer<float> device_weight = on_device(weight);
        const Buffer<float> device_bias = on_device(bias);

        for (const bool with_bias : {true, false}) {
          std::vector<float> expected(size);
          cpu::linear(x.data(),
                      weight.data(),
                      with_bias ? bias.data() : nullptr,
                      expected.data(),
                      rows,
                      in,
                      out);
          Output y(size);
          gpu::linear(device_x.data(),
                      device_weight.data(),
                      with_bias ? device_bias.data() : nullptr,
                      y.data(),
                      rows,
                      in,
                      out);
          EXPECT_TRUE(y.fetch());
          bool matches = true;
          for (int r = 0; r < rows; ++r) {
            for (int o = 0; o < out; ++o) {
              // Un producto escalar de `in` terminos mas el bias, calculado de
              // cualquier forma, queda a lo sumo a accumulated(in + 1) por la
              // suma de los valores absolutos de sus terminos del resultado
              // exacto. Dos formas distintas distan como mucho el doble.
              double magnitude =
                  with_bias ? std::fabs(static_cast<double>(bias[static_cast<std::size_t>(o)]))
                            : 0.0;
              for (int i = 0; i < in; ++i) {
                magnitude +=
                    std::fabs(static_cast<double>(x[static_cast<std::size_t>(r * in + i)]) *
                              static_cast<double>(weight[static_cast<std::size_t>(o * in + i)]));
              }
              const std::size_t index = static_cast<std::size_t>(r * out + o);
              const double tolerance = 2.0 * accumulated(in + 1) * magnitude;
              matches = same(worst_linear, y[index], expected[index], tolerance) && matches;
            }
          }
          EXPECT_TRUE(matches);
        }
      }
    }
  }
}

// Entradas entre -4 y 4, con un cero y dos valores lejos de cero donde entran.
std::vector<float> gelu_inputs(std::size_t count, std::uint32_t seed) {
  std::vector<float> values = pseudo_random(count, seed);
  for (float& value : values) {
    value *= 4.f;
  }
  if (count >= 7) {
    values[1] = 0.f;
    values[3] = 10.f;
    values[5] = -10.f;
  }
  return values;
}

void test_gelu() {
  std::uint32_t seed = 4000;
  for (const std::size_t count :
       {std::size_t{1}, std::size_t{7}, std::size_t{256}, std::size_t{257}, std::size_t{1000}}) {
    const std::vector<float> x = gelu_inputs(count, ++seed);
    std::vector<float> expected = x;
    cpu::gelu(expected.data(), count);
    const Buffer<float> device_x = on_device(x);

    // De un arreglo a otro y en el lugar.
    Output apart(count);
    gpu::gelu(device_x.data(), apart.data(), count);
    Output in_place(x);
    gpu::gelu(in_place.data(), in_place.data(), count);
    EXPECT_TRUE(apart.fetch());
    EXPECT_TRUE(in_place.fetch());
    bool matches = true;
    for (std::size_t i = 0; i < count; ++i) {
      // Lo unico distinto es erff: hasta 2 ulp de error en la GPU segun la
      // documentacion de CUDA y hasta 1 en la CPU, sobre un valor menor que 1.
      // Sumarle 1 y multiplicar por x / 2 lo deja en menos de 4.5 redondeos de
      // x. La cota de CUDA sale de pruebas y no esta garantizada: se dejan 8.
      const double tolerance = 8.0 * ROUNDING * std::fabs(static_cast<double>(x[i]));
      matches = same(worst_gelu, apart[i], expected[i], tolerance) && matches;
      matches = same(worst_gelu, in_place[i], expected[i], tolerance) && matches;
    }
    EXPECT_TRUE(matches);
  }
}

void test_add() {
  std::uint32_t seed = 5000;
  for (const std::size_t count :
       {std::size_t{1}, std::size_t{7}, std::size_t{256}, std::size_t{257}, std::size_t{1000}}) {
    const std::vector<float> x = pseudo_random(count, ++seed);
    const std::vector<float> y = pseudo_random(count, ++seed);
    std::vector<float> expected = y;
    cpu::add(expected.data(), x.data(), count);

    const Buffer<float> device_x = on_device(x);
    Output sum(y);
    gpu::add(sum.data(), device_x.data(), count);
    EXPECT_TRUE(sum.fetch());
    bool matches = true;
    for (std::size_t i = 0; i < count; ++i) {
      matches = same(worst_add, sum[i], expected[i], 0.0) && matches;
    }
    EXPECT_TRUE(matches);
  }
}

void test_causal_conv() {
  std::uint32_t seed = 6000;
  for (const int width : {1, 2, 4}) {
    for (const int channels : {1, 5, 16}) {
      // Con menos filas que width - 1, toda la entrada sale del historial.
      for (const int rows : {1, 2, 3, 7, 40}) {
        const std::size_t size = static_cast<std::size_t>(rows * channels);
        const std::vector<float> x = pseudo_random(size, ++seed);
        const std::vector<float> history =
            pseudo_random(static_cast<std::size_t>((width - 1) * channels), ++seed);
        const std::vector<float> weight =
            pseudo_random(static_cast<std::size_t>(channels * width), ++seed);
        const std::vector<float> bias = pseudo_random(static_cast<std::size_t>(channels), ++seed);
        std::vector<float> expected(size);
        cpu::causal_conv(x.data(),
                         history.data(),
                         weight.data(),
                         bias.data(),
                         expected.data(),
                         rows,
                         channels,
                         width);

        const Buffer<float> device_x = on_device(x);
        const Buffer<float> device_history = on_device(history);
        const Buffer<float> device_weight = on_device(weight);
        const Buffer<float> device_bias = on_device(bias);
        Output y(size);
        gpu::causal_conv(device_x.data(),
                         device_history.data(),
                         device_weight.data(),
                         device_bias.data(),
                         y.data(),
                         rows,
                         channels,
                         width);
        EXPECT_TRUE(y.fetch());
        bool matches = true;
        for (int t = 0; t < rows; ++t) {
          for (int c = 0; c < channels; ++c) {
            // Como en la capa lineal: el bias mas `width` productos.
            double magnitude = std::fabs(static_cast<double>(bias[static_cast<std::size_t>(c)]));
            for (int j = 0; j < width; ++j) {
              const int source = t - (width - 1) + j;
              const float input =
                  source >= 0
                      ? x[static_cast<std::size_t>(source * channels + c)]
                      : history[static_cast<std::size_t>((source + width - 1) * channels + c)];
              magnitude +=
                  std::fabs(static_cast<double>(weight[static_cast<std::size_t>(c * width + j)]) *
                            static_cast<double>(input));
            }
            const std::size_t index = static_cast<std::size_t>(t * channels + c);
            const double tolerance = 2.0 * accumulated(width + 1) * magnitude;
            matches = same(worst_causal_conv, y[index], expected[index], tolerance) && matches;
          }
        }
        EXPECT_TRUE(matches);
      }
    }
  }
}

void test_shift_history() {
  std::uint32_t seed = 6500;
  for (const int width : {1, 2, 4, 6}) {
    // Con menos filas que width - 1 sobreviven filas del historial anterior. 70
    // canales son mas de un bloque en la emulacion.
    for (const int rows : {1, 2, 3, 9}) {
      for (const int channels : {1, 70}) {
        const std::size_t size = static_cast<std::size_t>((width - 1) * channels);
        const std::vector<float> previous = pseudo_random(size, ++seed);
        const std::vector<float> x =
            pseudo_random(static_cast<std::size_t>(rows * channels), ++seed);
        std::vector<float> expected = previous;
        cpu::shift_history(expected.data(), x.data(), rows, channels, width);
        const Buffer<float> device_previous = on_device(previous);
        const Buffer<float> device_x = on_device(x);
        // De un arreglo a otro y en el lugar.
        Output apart(size);
        gpu::shift_history(
            device_previous.data(), device_x.data(), apart.data(), rows, channels, width);
        Output in_place(previous);
        gpu::shift_history(
            in_place.data(), device_x.data(), in_place.data(), rows, channels, width);
        EXPECT_TRUE(apart.fetch());
        EXPECT_TRUE(in_place.fetch());
        bool matches = true;
        for (std::size_t i = 0; i < size; ++i) {
          matches = same(worst_history, apart[i], expected[i], 0.0) && matches;
          matches = same(worst_history, in_place[i], expected[i], 0.0) && matches;
        }
        EXPECT_TRUE(matches);
      }
    }
  }
}

void test_store_keys_values() {
  struct Case {
    int rows;
    int first_pos;
    int n_heads;
    int head_dim;
    int capacity;
  };

  std::uint32_t seed = 7000;
  // 11 x 2 x 32 valores pasan de un bloque y no lo completan.
  for (const Case& c :
       {Case{1, 0, 1, 1, 1}, Case{1, 4, 2, 8, 9}, Case{3, 2, 3, 5, 7}, Case{11, 0, 4, 8, 11}}) {
    const int d_model = c.n_heads * c.head_dim;
    const std::size_t size = static_cast<std::size_t>(c.capacity * d_model);
    const std::vector<float> qkv =
        pseudo_random(static_cast<std::size_t>(c.rows * 3 * d_model), ++seed);
    // Los lugares de las otras posiciones tienen que quedar como estaban.
    std::vector<float> expected_keys(size, UNTOUCHED);
    std::vector<float> expected_values(size, UNTOUCHED);
    cpu::store_keys_values(qkv.data(),
                           expected_keys.data(),
                           expected_values.data(),
                           c.rows,
                           c.first_pos,
                           c.n_heads,
                           c.head_dim,
                           c.capacity);

    const Buffer<float> device_qkv = on_device(qkv);
    Output keys(size);
    Output values(size);
    gpu::store_keys_values(device_qkv.data(),
                           keys.data(),
                           values.data(),
                           c.rows,
                           c.first_pos,
                           c.n_heads,
                           c.head_dim,
                           c.capacity);
    EXPECT_TRUE(keys.fetch());
    EXPECT_TRUE(values.fetch());
    bool matches = true;
    for (std::size_t i = 0; i < size; ++i) {
      matches = same(worst_store, keys[i], expected_keys[i], 0.0) && matches;
      matches = same(worst_store, values[i], expected_values[i], 0.0) && matches;
    }
    EXPECT_TRUE(matches);
  }
}

struct AttentionCase {
  int rows;
  int first_pos;
  int n_heads;
  int head_dim;
  int window;
};

// Cuanto puede apartarse la salida de la consulta `r`, cabeza `h`, columna `j`
// de la que calcula la CPU. Los puntajes son productos escalares de head_dim
// terminos, con FMA en la GPU: difieren a lo sumo `score`. La resta del maximo
// suma otro tanto y el redondeo de la resta, que no pasa de `score`. La
// exponencial convierte esa diferencia en un error relativo; 8 redondeos dejan
// lugar a expf, que tiene hasta 2 ulp de error en la GPU y 1 en la CPU. Dividir
// por el total, que es una suma de las mismas exponenciales, lo duplica, y la
// mezcla agrega los redondeos de otra suma.
double attention_tolerance(const AttentionCase& c,
                           const std::vector<float>& queries,
                           const std::vector<float>& keys,
                           const std::vector<float>& values,
                           int capacity,
                           int r,
                           int h,
                           int j) {
  const int d_model = c.n_heads * c.head_dim;
  const int pos = c.first_pos + r;
  const int first_key = c.window > 0 ? std::max(0, pos - c.window + 1) : 0;
  const double scale = 1.0 / std::sqrt(static_cast<double>(c.head_dim));
  const float* query = queries.data() + r * 3 * d_model + h * c.head_dim;
  std::vector<double> scores;
  double magnitude = 0.0;
  for (int k = first_key; k <= pos; ++k) {
    const float* key = keys.data() + (h * capacity + k) * c.head_dim;
    double dot = 0.0;
    double absolute = 0.0;
    for (int i = 0; i < c.head_dim; ++i) {
      const double product = static_cast<double>(query[i]) * static_cast<double>(key[i]);
      dot += product;
      absolute += std::fabs(product);
    }
    scores.push_back(dot * scale);
    magnitude = std::max(magnitude, absolute * scale);
  }
  const double highest = *std::max_element(scores.begin(), scores.end());
  double total = 0.0;
  double mixed = 0.0;
  for (int k = first_key; k <= pos; ++k) {
    const double weight = std::exp(scores[static_cast<std::size_t>(k - first_key)] - highest);
    total += weight;
    mixed += weight * std::fabs(static_cast<double>(
                          values[static_cast<std::size_t>((h * capacity + k) * c.head_dim + j)]));
  }
  const int attended = pos - first_key + 1;
  const double score = 2.0 * accumulated(c.head_dim + 1) * magnitude;
  const double exponential = 4.0 * score + 8.0 * ROUNDING;
  return (2.0 * exponential + 4.0 * accumulated(attended + 1)) * mixed / total;
}

void test_attention() {
  const AttentionCase cases[] = {
      {1, 0, 1, 4, 0},    // una sola clave
      {1, 9, 4, 8, 0},    // un paso de decode
      {7, 3, 3, 5, 0},    // un tramo que sigue a otro
      {20, 0, 4, 8, 0},   // un prompt: pasa de un bloque en los tres kernels
      {20, 0, 4, 8, 3},   // con ventana
      {5, 20, 2, 16, 6},  // la ventana empieza despues de la clave 0
      {1, 30, 2, 8, 64},  // la ventana es mas larga que la secuencia
      {70, 0, 4, 2, 0},   // 280 pares de consulta y cabeza: dos bloques de softmax
  };
  std::uint32_t seed = 8000;
  for (const AttentionCase& c : cases) {
    const int d_model = c.n_heads * c.head_dim;
    // Dos lugares mas que las claves que hay: el paso entre cabezas es la
    // capacidad y no la cantidad de claves.
    const int capacity = c.first_pos + c.rows + 2;
    const std::size_t cache = static_cast<std::size_t>(capacity * d_model);
    const std::size_t size = static_cast<std::size_t>(c.rows * d_model);
    std::vector<float> queries =
        pseudo_random(static_cast<std::size_t>(c.rows * 3 * d_model), ++seed);
    for (float& query : queries) {
      query *= 4.f;  // puntajes repartidos: que el softmax no salga parejo
    }
    const std::vector<float> keys = pseudo_random(cache, ++seed);
    const std::vector<float> values = pseudo_random(cache, ++seed);
    std::vector<float> expected(size);
    cpu::attention(queries.data(),
                   3 * d_model,
                   keys.data(),
                   values.data(),
                   expected.data(),
                   c.rows,
                   c.first_pos,
                   c.n_heads,
                   c.head_dim,
                   capacity,
                   c.window);

    const Buffer<float> device_queries = on_device(queries);
    const Buffer<float> device_keys = on_device(keys);
    const Buffer<float> device_values = on_device(values);
    // La matriz de puntajes empieza con NaN: si un kernel leyera el lugar de
    // una clave que la consulta no atiende, la salida seria NaN.
    Output scores(std::vector<float>(gpu::attention_scores_size(c.rows, c.first_pos, c.n_heads),
                                     std::numeric_limits<float>::quiet_NaN()));
    Output out(size);
    gpu::attention(device_queries.data(),
                   3 * d_model,
                   device_keys.data(),
                   device_values.data(),
                   scores.data(),
                   out.data(),
                   c.rows,
                   c.first_pos,
                   c.n_heads,
                   c.head_dim,
                   capacity,
                   c.window);
    EXPECT_TRUE(scores.fetch());
    EXPECT_TRUE(out.fetch());
    bool matches = true;
    for (int r = 0; r < c.rows; ++r) {
      for (int h = 0; h < c.n_heads; ++h) {
        for (int j = 0; j < c.head_dim; ++j) {
          const std::size_t index = static_cast<std::size_t>(r * d_model + h * c.head_dim + j);
          const double tolerance = attention_tolerance(c, queries, keys, values, capacity, r, h, j);
          matches = same(worst_attention, out[index], expected[index], tolerance) && matches;
        }
      }
    }
    EXPECT_TRUE(matches);

    // Lo que quedo en la matriz: las partes de cada consulta suman 1 sobre las
    // claves que atiende, y los lugares de las demas siguen sin tocar.
    const int columns = c.first_pos + c.rows;
    bool parts_are_right = true;
    for (int pair = 0; pair < c.rows * c.n_heads; ++pair) {
      const int pos = c.first_pos + pair / c.n_heads;
      const int first_key = c.window > 0 ? std::max(0, pos - c.window + 1) : 0;
      double sum = 0.0;
      for (int k = 0; k < columns; ++k) {
        const float part = scores[static_cast<std::size_t>(pair * columns + k)];
        if (k >= first_key && k <= pos) {
          sum += static_cast<double>(part);
        } else {
          parts_are_right = parts_are_right && std::isnan(part);
        }
      }
      parts_are_right = parts_are_right && std::fabs(sum - 1.0) <= 1e-5;
    }
    EXPECT_TRUE(parts_are_right);
  }
}

// Puntajes tan grandes que su exponencial desborda si no se resta el maximo.
void test_attention_with_large_scores() {
  const std::vector<float> queries = {1000.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const std::vector<float> keys = {1.f, 0.f, 2.f, 0.f};
  const std::vector<float> values = {5.f, 6.f, 1.f, 2.f};
  const Buffer<float> device_queries = on_device(queries);
  const Buffer<float> device_keys = on_device(keys);
  const Buffer<float> device_values = on_device(values);
  Output scores(gpu::attention_scores_size(1, 1, 1));
  Output out(2);
  gpu::attention(device_queries.data(),
                 6,
                 device_keys.data(),
                 device_values.data(),
                 scores.data(),
                 out.data(),
                 1,
                 1,
                 1,
                 2,
                 2,
                 0);
  EXPECT_TRUE(out.fetch());
  EXPECT_TRUE(out[0] == 1.f && out[1] == 2.f);
}

// Sin filas o sin valores no hay nada que lanzar, y no es un error.
void test_nothing_to_do() {
  gpu::embed(nullptr, 0, nullptr, nullptr, nullptr, 0, 16);
  gpu::layer_norm(nullptr, nullptr, nullptr, nullptr, 0, 16);
  gpu::linear(nullptr, nullptr, nullptr, nullptr, 0, 8, 16);
  gpu::gelu(nullptr, nullptr, 0);
  gpu::add(nullptr, nullptr, 0);
  gpu::causal_conv(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 16, 4);
  gpu::store_keys_values(nullptr, nullptr, nullptr, 0, 0, 4, 8, 16);
  gpu::attention(nullptr, 96, nullptr, nullptr, nullptr, nullptr, 0, 0, 4, 8, 16, 0);
  EXPECT_TRUE(cudaGetLastError() == cudaSuccess);
}

// Lo que no se puede numerar con 32 bits se rechaza antes de lanzar nada.
void test_too_many_threads() {
  constexpr std::size_t TOO_MANY = std::size_t{1} << 32;
  EXPECT_TRUE(throws<std::length_error>([] {
    gpu::gelu(nullptr, nullptr, TOO_MANY);
  }));
  EXPECT_TRUE(throws<std::length_error>([] {
    gpu::add(nullptr, nullptr, TOO_MANY);
  }));
  EXPECT_TRUE(throws<std::length_error>([] {
    gpu::linear(nullptr, nullptr, nullptr, nullptr, 1 << 16, 1, 1 << 16);
  }));
  EXPECT_TRUE(cudaGetLastError() == cudaSuccess);
}

void print_worst(const Worst& worst) {
  if (worst.error == 0.0) {
    std::printf(
        "%-12s %7zu valores comparados, identicos a los de CPU\n", worst.kernel, worst.compared);
  } else {
    std::printf(
        "%-12s %7zu valores comparados, error maximo %.3g, hasta el %.2g %% de su tolerancia\n",
        worst.kernel,
        worst.compared,
        worst.error,
        100.0 * worst.share);
  }
}

}

int main() {
  test_embed();
  test_layer_norm();
  test_linear();
  test_gelu();
  test_add();
  test_causal_conv();
  test_shift_history();
  test_store_keys_values();
  test_attention();
  test_attention_with_large_scores();
  test_nothing_to_do();
  test_too_many_threads();

  std::printf("backend: %s\n", CUDA_BACKEND);
  for (const Worst* worst : {&worst_embed,
                             &worst_layer_norm,
                             &worst_linear,
                             &worst_gelu,
                             &worst_add,
                             &worst_causal_conv,
                             &worst_history,
                             &worst_store,
                             &worst_attention}) {
    print_worst(*worst);
  }
  return test::finish("gpu_kernels_test");
}
