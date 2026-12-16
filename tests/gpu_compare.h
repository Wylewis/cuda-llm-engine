#pragma once

// Lo comun a las pruebas que comparan kernels de GPU con los de CPU.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "cuda_compat.h"
#include "src/engine/gpu_buffer.h"

namespace test {

// El error relativo maximo de redondear una operacion en float: 2^-24.
inline constexpr double ROUNDING = 5.9604644775390625e-8;

// Cota del error relativo que acumulan n redondeos seguidos (Higham,
// "Accuracy and Stability of Numerical Algorithms", lema 3.1).
inline double accumulated(int n) {
  return n * ROUNDING / (1.0 - n * ROUNDING);
}

// Valores entre -1 y 1, siempre los mismos.
inline std::vector<float> pseudo_random(std::size_t count, std::uint32_t seed) {
  std::vector<float> values(count);
  std::uint32_t state = seed;
  for (float& value : values) {
    state = state * 1664525u + 1013904223u;
    value = static_cast<float>(state >> 8) / 8388608.0f - 1.0f;
  }
  return values;
}

inline engine::gpu::Buffer<float> on_device(const std::vector<float>& values) {
  return engine::gpu::Buffer<float>(values.data(), values.size());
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
inline double attention_tolerance(const AttentionCase& c,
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

// Los que prueban toda version de la atencion.
inline const AttentionCase ATTENTION_CASES[] = {
    {1, 0, 1, 4, 0},    // una sola clave
    {1, 9, 4, 8, 0},    // un paso de decode
    {7, 3, 3, 5, 0},    // un tramo que sigue a otro
    {20, 0, 4, 8, 0},   // un prompt: pasa de un bloque en los tres kernels
    {20, 0, 4, 8, 3},   // con ventana
    {5, 20, 2, 16, 6},  // la ventana empieza despues de la clave 0
    {1, 30, 2, 8, 64},  // la ventana es mas larga que la secuencia
    {70, 0, 4, 2, 0},   // 280 pares de consulta y cabeza: dos bloques de softmax
};

}
