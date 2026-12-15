// Cada operacion del motor de CPU contra valores calculados a mano o contra su
// definicion escrita de la forma mas directa, en doble precision.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "expect.h"
#include "src/engine/cpu_kernels.h"

namespace {

namespace cpu = engine::cpu;

constexpr float TOLERANCE = 1e-5f;

bool close(const std::vector<float>& actual, const std::vector<float>& expected) {
  return actual.size() == expected.size() &&
         test::max_abs_error(actual.data(), expected.data(), static_cast<int>(actual.size())) <=
             TOLERANCE;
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

void test_embed() {
  const std::vector<float> tok_emb = {1, 2, 3, 4, 5, 6};
  const std::vector<float> pos_emb = {10, 20, 30, 40, 50, 60, 70, 80};
  const std::uint16_t tokens[] = {2, 0};
  std::vector<float> x(4);
  cpu::embed(tokens, 1, tok_emb.data(), pos_emb.data(), x.data(), 2, 2);
  EXPECT_TRUE((x == std::vector<float>{35, 46, 51, 62}));
}

void test_layer_norm() {
  // Media 2.5 y varianza sesgada 1.25.
  const std::vector<float> x = {1, 2, 3, 4, 7, 7, 7, 7};
  const std::vector<float> ones = {1, 1, 1, 1};
  const std::vector<float> zeros = {0, 0, 0, 0};
  std::vector<float> y(8);
  cpu::layer_norm(x.data(), ones.data(), zeros.data(), y.data(), 2, 4);
  const float unit = 1.0f / std::sqrt(1.25f + 1e-5f);
  EXPECT_TRUE(close(y, {-1.5f * unit, -0.5f * unit, 0.5f * unit, 1.5f * unit, 0, 0, 0, 0}));

  const std::vector<float> weight = {2, 0.5f, -1, 3};
  const std::vector<float> bias = {0.1f, 0.2f, 0.3f, 0.4f};
  cpu::layer_norm(x.data(), weight.data(), bias.data(), y.data(), 2, 4);
  EXPECT_TRUE(close(y,
                    {-3.0f * unit + 0.1f,
                     -0.25f * unit + 0.2f,
                     -0.5f * unit + 0.3f,
                     4.5f * unit + 0.4f,
                     // Una fila constante queda en el bias: no divide por cero.
                     0.1f,
                     0.2f,
                     0.3f,
                     0.4f}));

  // Con una varianza de 1.25e-6, el resultado lo decide eps = 1e-5.
  const std::vector<float> small = {0.001f, 0.002f, 0.003f, 0.004f};
  std::vector<float> normalized(4);
  cpu::layer_norm(small.data(), ones.data(), zeros.data(), normalized.data(), 1, 4);
  const float small_unit = 0.001f / std::sqrt(1.25e-6f + 1e-5f);
  EXPECT_TRUE(close(
      normalized, {-1.5f * small_unit, -0.5f * small_unit, 0.5f * small_unit, 1.5f * small_unit}));
}

void test_linear() {
  // x de 2 x 3 y una matriz de 2 x 3, como nn.Linear(3, 2).
  const std::vector<float> x = {1, 2, 3, -1, 0, 4};
  const std::vector<float> weight = {1, 0, 2, 0.5f, -1, 1};
  const std::vector<float> bias = {10, 20};
  std::vector<float> y(4);
  cpu::linear(x.data(), weight.data(), bias.data(), y.data(), 2, 3, 2);
  EXPECT_TRUE((y == std::vector<float>{17, 21.5f, 17, 23.5f}));

  cpu::linear(x.data(), weight.data(), nullptr, y.data(), 2, 3, 2);
  EXPECT_TRUE((y == std::vector<float>{7, 1.5f, 7, 3.5f}));
}

void test_transpose() {
  // De 2 x 3 a 3 x 2.
  const std::vector<float> matrix = {1, 2, 3, 4, 5, 6};
  std::vector<float> transposed(6);
  cpu::transpose(matrix.data(), transposed.data(), 2, 3);
  EXPECT_TRUE((transposed == std::vector<float>{1, 4, 2, 5, 3, 6}));
}

void test_linear_variants() {
  // Las formas rapidas contra `linear`, con tamanos que no son multiplos de 4
  // ni de 8 para pasar por los restos de cada lazo.
  std::uint32_t seed = 100;
  for (const int in : {1, 3, 7, 8, 9, 16, 33}) {
    for (const int out : {1, 2, 5, 17}) {
      for (const int rows : {1, 2, 3, 4, 5, 8, 9}) {
        const std::vector<float> x = pseudo_random(static_cast<std::size_t>(rows * in), ++seed);
        const std::vector<float> weight = pseudo_random(static_cast<std::size_t>(out * in), ++seed);
        const std::vector<float> bias = pseudo_random(static_cast<std::size_t>(out), ++seed);
        std::vector<float> weight_t(weight.size());
        cpu::transpose(weight.data(), weight_t.data(), out, in);

        for (const float* b : {bias.data(), static_cast<const float*>(nullptr)}) {
          const std::size_t size = static_cast<std::size_t>(rows * out);
          std::vector<float> expected(size);
          std::vector<float> axpy(size, 99.f);
          std::vector<float> blocked(size, 99.f);
          std::vector<float> unrolled(size, 99.f);
          cpu::linear(x.data(), weight.data(), b, expected.data(), rows, in, out);
          cpu::linear_axpy(x.data(), weight_t.data(), b, axpy.data(), rows, in, out);
          cpu::linear_axpy_blocked(x.data(), weight_t.data(), b, blocked.data(), rows, in, out);
          cpu::linear_unrolled(x.data(), weight.data(), b, unrolled.data(), rows, in, out);

          // Las mismas sumas en el mismo orden: identico, no solo parecido.
          EXPECT_TRUE(axpy == expected);
          EXPECT_TRUE(blocked == expected);
          // Con varios acumuladores cambia el orden de las sumas. Con menos de
          // 8 entradas no llega a usarlos y tambien es identico.
          EXPECT_TRUE(close(unrolled, expected));
          if (in < 8) {
            EXPECT_TRUE(unrolled == expected);
          }
        }
      }
    }
  }
}

void test_linear_slice() {
  // Una capa armada con franjas de salidas da lo mismo que la capa entera, y
  // cada franja escribe solo sus salidas.
  std::uint32_t seed = 200;
  for (const int in : {3, 8}) {
    for (const int out : {1, 5, 17, 40}) {
      for (const int rows : {1, 3, 4, 9}) {
        const std::vector<float> x = pseudo_random(static_cast<std::size_t>(rows * in), ++seed);
        const std::vector<float> weight = pseudo_random(static_cast<std::size_t>(out * in), ++seed);
        const std::vector<float> bias = pseudo_random(static_cast<std::size_t>(out), ++seed);
        std::vector<float> weight_t(weight.size());
        cpu::transpose(weight.data(), weight_t.data(), out, in);

        for (const float* b : {bias.data(), static_cast<const float*>(nullptr)}) {
          const std::size_t size = static_cast<std::size_t>(rows * out);
          std::vector<float> expected(size);
          cpu::linear(x.data(), weight.data(), b, expected.data(), rows, in, out);

          const int cuts[] = {0, out / 3, out / 3, (2 * out + 2) / 3, out};
          std::vector<float> y(size, 99.f);
          for (int c = 0; c + 1 < 5; ++c) {
            cpu::linear_axpy_blocked_slice(
                x.data(), weight_t.data(), b, y.data(), rows, in, out, cuts[c], cuts[c + 1]);
          }
          EXPECT_TRUE(y == expected);

          std::vector<float> one(size, 99.f);
          const int begin = out / 2;
          const int end = out - out / 4;
          cpu::linear_axpy_blocked_slice(
              x.data(), weight_t.data(), b, one.data(), rows, in, out, begin, end);
          bool only_its_outputs = true;
          for (int r = 0; r < rows; ++r) {
            for (int o = 0; o < out; ++o) {
              const std::size_t at = static_cast<std::size_t>(r * out + o);
              const float wanted = o >= begin && o < end ? expected[at] : 99.f;
              only_its_outputs = only_its_outputs && one[at] == wanted;
            }
          }
          EXPECT_TRUE(only_its_outputs);
        }
      }
    }
  }
}

void test_gelu() {
  std::vector<float> x = {0, 1, -1, 3, -3, 0.5f, -10};
  std::vector<float> expected;
  for (const float value : x) {
    const double v = value;
    expected.push_back(static_cast<float>(0.5 * v * (1.0 + std::erf(v / std::sqrt(2.0)))));
  }
  cpu::gelu(x.data(), x.size());
  EXPECT_TRUE(close(x, expected));
  EXPECT_TRUE(x[0] == 0.f);
  EXPECT_TRUE(std::fabs(x[1] - 0.8413447f) <= TOLERANCE);
  EXPECT_TRUE(std::fabs(x[2] + 0.1586553f) <= TOLERANCE);
}

void test_add() {
  std::vector<float> y = {1, 2, 3};
  const std::vector<float> x = {10, -2, 0.5f};
  cpu::add(y.data(), x.data(), 3);
  EXPECT_TRUE((y == std::vector<float>{11, 0, 3.5f}));
}

void test_causal_conv() {
  // Dos canales, filtro de tres posiciones: el ultimo peso multiplica a la
  // posicion actual y los anteriores a las dos que la preceden.
  const std::vector<float> weight = {1, 10, 100, -1, 0, 2};
  const std::vector<float> bias = {0.5f, -0.5f};
  const std::vector<float> x = {1, 1, 2, 3, 4, 5, 8, 7};
  const std::vector<float> expected = {100.5f, 1.5f, 210.5f, 5.5f, 421.5f, 8.5f, 842.5f, 10.5f};

  std::vector<float> history(4, 0.f);
  std::vector<float> y(8);
  cpu::causal_conv(x.data(), history.data(), weight.data(), bias.data(), y.data(), 4, 2, 3);
  EXPECT_TRUE(y == expected);

  // Por partes da lo mismo: la historia lleva las filas que cada parte necesita.
  for (const int first_part : {1, 2, 3}) {
    std::vector<float> chunked(8, -1.f);
    std::fill(history.begin(), history.end(), 0.f);
    cpu::causal_conv(
        x.data(), history.data(), weight.data(), bias.data(), chunked.data(), first_part, 2, 3);
    cpu::shift_history(history.data(), x.data(), first_part, 2, 3);
    cpu::causal_conv(x.data() + 2 * first_part,
                     history.data(),
                     weight.data(),
                     bias.data(),
                     chunked.data() + 2 * first_part,
                     4 - first_part,
                     2,
                     3);
    EXPECT_TRUE(chunked == expected);
  }

  // De a una fila, como en el decode.
  std::vector<float> stepped(8);
  std::fill(history.begin(), history.end(), 0.f);
  for (int t = 0; t < 4; ++t) {
    cpu::causal_conv(x.data() + 2 * t,
                     history.data(),
                     weight.data(),
                     bias.data(),
                     stepped.data() + 2 * t,
                     1,
                     2,
                     3);
    cpu::shift_history(history.data(), x.data() + 2 * t, 1, 2, 3);
  }
  EXPECT_TRUE(stepped == expected);

  // Con un filtro de una posicion no hay historia.
  const std::vector<float> narrow = {3, -2};
  cpu::causal_conv(x.data(), nullptr, narrow.data(), bias.data(), y.data(), 4, 2, 1);
  EXPECT_TRUE((y == std::vector<float>{3.5f, -2.5f, 6.5f, -6.5f, 12.5f, -10.5f, 24.5f, -14.5f}));
  cpu::shift_history(nullptr, x.data(), 4, 2, 1);
}

void test_shift_history() {
  // Filtro de tres posiciones y un canal: se guardan las dos ultimas filas.
  std::vector<float> history = {1, 2};
  const std::vector<float> x = {3, 4, 5};
  cpu::shift_history(history.data(), x.data(), 1, 1, 3);
  EXPECT_TRUE((history == std::vector<float>{2, 3}));
  cpu::shift_history(history.data(), x.data(), 2, 1, 3);
  EXPECT_TRUE((history == std::vector<float>{3, 4}));
  cpu::shift_history(history.data(), x.data(), 3, 1, 3);
  EXPECT_TRUE((history == std::vector<float>{4, 5}));

  // Con cuatro posiciones y dos canales, una fila nueva desplaza a la mas vieja.
  std::vector<float> wide = {1, 1, 2, 2, 3, 3};
  const std::vector<float> row = {9, 8};
  cpu::shift_history(wide.data(), row.data(), 1, 2, 4);
  EXPECT_TRUE((wide == std::vector<float>{2, 2, 3, 3, 9, 8}));
}

void test_store_keys_values() {
  // Dos cabezas de dos dimensiones y lugar para tres posiciones.
  const std::vector<float> qkv = {
      // q            k               v
      0, 0, 0, 0, 11, 12, 13, 14, 21, 22, 23, 24, 0, 0, 0, 0, 31, 32, 33, 34, 41, 42, 43, 44,
  };
  std::vector<float> keys(12, 0.f);
  std::vector<float> values(12, 0.f);
  cpu::store_keys_values(qkv.data(), keys.data(), values.data(), 2, 1, 2, 2, 3);
  // Cabeza 0: posiciones 0, 1 y 2; despues la cabeza 1.
  EXPECT_TRUE((keys == std::vector<float>{0, 0, 11, 12, 31, 32, 0, 0, 13, 14, 33, 34}));
  EXPECT_TRUE((values == std::vector<float>{0, 0, 21, 22, 41, 42, 0, 0, 23, 24, 43, 44}));
}

// La atencion segun su definicion, sin cuidar nada mas que la claridad.
std::vector<float> reference_attention(const std::vector<float>& queries,
                                       const std::vector<float>& keys,
                                       const std::vector<float>& values,
                                       int positions,
                                       int n_heads,
                                       int head_dim,
                                       int window) {
  const int d_model = n_heads * head_dim;
  std::vector<float> out(static_cast<std::size_t>(positions) * d_model);
  for (int p = 0; p < positions; ++p) {
    for (int h = 0; h < n_heads; ++h) {
      std::vector<double> weights;
      std::vector<int> allowed;
      for (int k = 0; k <= p; ++k) {
        if (window > 0 && p - k >= window) {
          continue;
        }
        double dot = 0.0;
        for (int j = 0; j < head_dim; ++j) {
          dot += static_cast<double>(
                     queries[static_cast<std::size_t>(p * d_model + h * head_dim + j)]) *
                 keys[static_cast<std::size_t>((h * positions + k) * head_dim + j)];
        }
        weights.push_back(std::exp(dot / std::sqrt(static_cast<double>(head_dim))));
        allowed.push_back(k);
      }
      double total = 0.0;
      for (const double weight : weights) {
        total += weight;
      }
      for (int j = 0; j < head_dim; ++j) {
        double mixed = 0.0;
        for (std::size_t i = 0; i < allowed.size(); ++i) {
          mixed += weights[i] / total *
                   values[static_cast<std::size_t>((h * positions + allowed[i]) * head_dim + j)];
        }
        out[static_cast<std::size_t>(p * d_model + h * head_dim + j)] = static_cast<float>(mixed);
      }
    }
  }
  return out;
}

void test_attention_matches_definition() {
  const int positions = 6;
  const int n_heads = 2;
  const int head_dim = 3;
  const int d_model = n_heads * head_dim;
  const std::vector<float> queries =
      pseudo_random(static_cast<std::size_t>(positions * d_model), 1);
  const std::vector<float> keys = pseudo_random(static_cast<std::size_t>(positions * d_model), 2);
  const std::vector<float> values = pseudo_random(static_cast<std::size_t>(positions * d_model), 3);

  for (const int window : {0, 1, 2, 4, 6, 100}) {
    const std::vector<float> expected =
        reference_attention(queries, keys, values, positions, n_heads, head_dim, window);

    std::vector<float> whole(expected.size());
    cpu::attention(queries.data(),
                   d_model,
                   keys.data(),
                   values.data(),
                   whole.data(),
                   positions,
                   0,
                   n_heads,
                   head_dim,
                   positions,
                   window);
    EXPECT_TRUE(close(whole, expected));

    // Una consulta por vez desde su posicion, como en el decode.
    std::vector<float> stepped(expected.size());
    for (int p = 0; p < positions; ++p) {
      cpu::attention(queries.data() + p * d_model,
                     d_model,
                     keys.data(),
                     values.data(),
                     stepped.data() + p * d_model,
                     1,
                     p,
                     n_heads,
                     head_dim,
                     positions,
                     window);
    }
    EXPECT_TRUE(stepped == whole);
  }

  // Sin ventana, la ventana del tamano de la secuencia y una mas grande dan lo mismo.
  const std::vector<float> full =
      reference_attention(queries, keys, values, positions, n_heads, head_dim, 0);
  EXPECT_TRUE(full == reference_attention(queries, keys, values, positions, n_heads, head_dim, 6));
  // Y una ventana mas corta, no.
  EXPECT_TRUE(
      !close(full, reference_attention(queries, keys, values, positions, n_heads, head_dim, 2)));
}

void test_attention_simple_cases() {
  const int positions = 4;
  const int n_heads = 2;
  const int head_dim = 2;
  const int d_model = 4;
  const std::vector<float> values = pseudo_random(static_cast<std::size_t>(positions * d_model), 7);
  const std::vector<float> queries =
      pseudo_random(static_cast<std::size_t>(positions * d_model), 8);
  std::vector<float> out(static_cast<std::size_t>(positions * d_model));

  // Con todas las claves en cero cada posicion promedia los valores que ve.
  const std::vector<float> zero_keys(static_cast<std::size_t>(positions * d_model), 0.f);
  cpu::attention(queries.data(),
                 d_model,
                 zero_keys.data(),
                 values.data(),
                 out.data(),
                 positions,
                 0,
                 n_heads,
                 head_dim,
                 positions,
                 0);
  for (int p = 0; p < positions; ++p) {
    for (int h = 0; h < n_heads; ++h) {
      for (int j = 0; j < head_dim; ++j) {
        float mean = 0.f;
        for (int k = 0; k <= p; ++k) {
          mean += values[static_cast<std::size_t>((h * positions + k) * head_dim + j)];
        }
        mean /= static_cast<float>(p + 1);
        EXPECT_TRUE(std::fabs(out[static_cast<std::size_t>(p * d_model + h * head_dim + j)] -
                              mean) <= TOLERANCE);
      }
    }
  }

  // Con ventana 1 cada posicion solo se ve a si misma: sale su propio valor.
  const std::vector<float> keys = pseudo_random(static_cast<std::size_t>(positions * d_model), 9);
  cpu::attention(queries.data(),
                 d_model,
                 keys.data(),
                 values.data(),
                 out.data(),
                 positions,
                 0,
                 n_heads,
                 head_dim,
                 positions,
                 1);
  for (int p = 0; p < positions; ++p) {
    for (int h = 0; h < n_heads; ++h) {
      for (int j = 0; j < head_dim; ++j) {
        EXPECT_TRUE(out[static_cast<std::size_t>(p * d_model + h * head_dim + j)] ==
                    values[static_cast<std::size_t>((h * positions + p) * head_dim + j)]);
      }
    }
  }

  // Las consultas pueden venir dentro de filas mas anchas, como las de qkv.
  std::vector<float> wide(static_cast<std::size_t>(positions * 3 * d_model), 99.f);
  for (int p = 0; p < positions; ++p) {
    for (int c = 0; c < d_model; ++c) {
      wide[static_cast<std::size_t>(p * 3 * d_model + c)] =
          queries[static_cast<std::size_t>(p * d_model + c)];
    }
  }
  std::vector<float> narrow_out(out.size());
  std::vector<float> wide_out(out.size());
  cpu::attention(queries.data(),
                 d_model,
                 keys.data(),
                 values.data(),
                 narrow_out.data(),
                 positions,
                 0,
                 n_heads,
                 head_dim,
                 positions,
                 0);
  cpu::attention(wide.data(),
                 3 * d_model,
                 keys.data(),
                 values.data(),
                 wide_out.data(),
                 positions,
                 0,
                 n_heads,
                 head_dim,
                 positions,
                 0);
  EXPECT_TRUE(wide_out == narrow_out);

  // Una posicion no depende de las claves y los valores que vienen despues.
  std::vector<float> later_keys = keys;
  std::vector<float> later_values = values;
  for (int h = 0; h < n_heads; ++h) {
    for (int j = 0; j < head_dim; ++j) {
      later_keys[static_cast<std::size_t>((h * positions + 3) * head_dim + j)] += 5.f;
      later_values[static_cast<std::size_t>((h * positions + 3) * head_dim + j)] -= 5.f;
    }
  }
  std::vector<float> changed_out(out.size());
  cpu::attention(queries.data(),
                 d_model,
                 later_keys.data(),
                 later_values.data(),
                 changed_out.data(),
                 positions,
                 0,
                 n_heads,
                 head_dim,
                 positions,
                 0);
  for (int i = 0; i < 3 * d_model; ++i) {
    EXPECT_TRUE(changed_out[static_cast<std::size_t>(i)] ==
                narrow_out[static_cast<std::size_t>(i)]);
  }
  EXPECT_TRUE(changed_out[static_cast<std::size_t>(3 * d_model)] !=
              narrow_out[static_cast<std::size_t>(3 * d_model)]);
}

void test_attention_with_large_scores() {
  // Puntajes de miles: sin restar el maximo, la exponencial desbordaria.
  const std::vector<float> queries = {100, 100};
  const std::vector<float> keys = {100, 100, 99, 100};
  const std::vector<float> values = {1, 2, 3, 4};
  std::vector<float> out(2);
  cpu::attention(queries.data(), 2, keys.data(), values.data(), out.data(), 1, 1, 1, 2, 2, 0);
  EXPECT_TRUE(std::isfinite(out[0]) && std::isfinite(out[1]));
  // La primera clave gana por 100 / sqrt(2): se lleva todo el peso.
  EXPECT_TRUE(close(out, {1, 2}));
}

void test_attention_pairs() {
  // La atencion armada de a pares intercalados da lo mismo que la entera, y
  // cada llamada escribe solo sus pares.
  struct Case {
    int rows;
    int first_pos;
    int n_heads;
    int head_dim;
    int window;
  };

  const Case cases[] = {{1, 0, 1, 4, 0}, {1, 6, 4, 8, 0}, {7, 0, 2, 4, 0}, {6, 3, 3, 5, 4}};
  std::uint32_t seed = 400;
  for (const Case& c : cases) {
    const int d_model = c.n_heads * c.head_dim;
    const int capacity = c.first_pos + c.rows;
    const std::size_t cache = static_cast<std::size_t>(capacity) * d_model;
    const std::vector<float> queries =
        pseudo_random(static_cast<std::size_t>(c.rows) * 3 * d_model, ++seed);
    const std::vector<float> keys = pseudo_random(cache, ++seed);
    const std::vector<float> values = pseudo_random(cache, ++seed);
    const auto pairs = [&](std::vector<float>& out, int first, int step) {
      cpu::attention_pairs(queries.data(),
                           3 * d_model,
                           keys.data(),
                           values.data(),
                           out.data(),
                           c.rows,
                           c.first_pos,
                           c.n_heads,
                           c.head_dim,
                           capacity,
                           c.window,
                           first,
                           step);
    };
    std::vector<float> expected(static_cast<std::size_t>(c.rows) * d_model);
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

    for (const int step : {1, 2, 3, 5}) {
      std::vector<float> out(expected.size(), 99.f);
      for (int first = 0; first < step; ++first) {
        pairs(out, first, step);
      }
      EXPECT_TRUE(out == expected);
    }

    std::vector<float> some(expected.size(), 99.f);
    pairs(some, 1, 3);
    bool only_its_pairs = true;
    for (int pair = 0; pair < c.rows * c.n_heads; ++pair) {
      for (int j = 0; j < c.head_dim; ++j) {
        const std::size_t at = static_cast<std::size_t>(pair * c.head_dim + j);
        const float wanted = pair % 3 == 1 ? expected[at] : 99.f;
        only_its_pairs = only_its_pairs && some[at] == wanted;
      }
    }
    EXPECT_TRUE(only_its_pairs);
  }
}

void test_argmax() {
  const std::vector<float> values = {-1, 3, 2, 3, 0};
  EXPECT_TRUE(cpu::argmax(values.data(), 5) == 1);
  EXPECT_TRUE(cpu::argmax(values.data(), 1) == 0);
  EXPECT_TRUE(cpu::argmax(values.data() + 2, 3) == 1);
  const std::vector<float> negative = {-5, -2, -9};
  EXPECT_TRUE(cpu::argmax(negative.data(), 3) == 1);
}

}

int main() {
  test_embed();
  test_layer_norm();
  test_linear();
  test_transpose();
  test_linear_variants();
  test_linear_slice();
  test_gelu();
  test_add();
  test_causal_conv();
  test_shift_history();
  test_store_keys_values();
  test_attention_matches_definition();
  test_attention_simple_cases();
  test_attention_with_large_scores();
  test_attention_pairs();
  test_argmax();
  return test::finish("cpu_kernels_test");
}
