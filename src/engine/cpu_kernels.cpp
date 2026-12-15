#include "src/engine/cpu_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace engine::cpu {

namespace {

constexpr float LAYERNORM_EPS = 1e-5f;
constexpr float INV_SQRT_2 = 0.70710678118654752440f;

}

void embed(const std::uint16_t* tokens,
           int first_pos,
           const float* tok_emb,
           const float* pos_emb,
           float* x,
           int rows,
           int width) {
  for (int r = 0; r < rows; ++r) {
    const float* token_row = tok_emb + static_cast<std::size_t>(tokens[r]) * width;
    const float* position_row = pos_emb + static_cast<std::size_t>(first_pos + r) * width;
    float* row = x + static_cast<std::size_t>(r) * width;
    for (int c = 0; c < width; ++c) {
      row[c] = token_row[c] + position_row[c];
    }
  }
}

void layer_norm(
    const float* x, const float* weight, const float* bias, float* y, int rows, int width) {
  for (int r = 0; r < rows; ++r) {
    const float* in = x + static_cast<std::size_t>(r) * width;
    float* out = y + static_cast<std::size_t>(r) * width;
    float sum = 0.f;
    for (int c = 0; c < width; ++c) {
      sum += in[c];
    }
    const float mean = sum / static_cast<float>(width);
    float squares = 0.f;
    for (int c = 0; c < width; ++c) {
      const float centered = in[c] - mean;
      squares += centered * centered;
    }
    const float scale = 1.f / std::sqrt(squares / static_cast<float>(width) + LAYERNORM_EPS);
    for (int c = 0; c < width; ++c) {
      out[c] = (in[c] - mean) * scale * weight[c] + bias[c];
    }
  }
}

void linear(
    const float* x, const float* weight, const float* bias, float* y, int rows, int in, int out) {
  for (int r = 0; r < rows; ++r) {
    const float* x_row = x + static_cast<std::size_t>(r) * in;
    float* y_row = y + static_cast<std::size_t>(r) * out;
    for (int o = 0; o < out; ++o) {
      const float* w_row = weight + static_cast<std::size_t>(o) * in;
      float sum = 0.f;
      for (int i = 0; i < in; ++i) {
        sum += x_row[i] * w_row[i];
      }
      y_row[o] = bias != nullptr ? sum + bias[o] : sum;
    }
  }
}

void linear_unrolled(
    const float* x, const float* weight, const float* bias, float* y, int rows, int in, int out) {
  constexpr int LANES = 8;
  for (int r = 0; r < rows; ++r) {
    const float* x_row = x + static_cast<std::size_t>(r) * in;
    float* y_row = y + static_cast<std::size_t>(r) * out;
    for (int o = 0; o < out; ++o) {
      const float* w_row = weight + static_cast<std::size_t>(o) * in;
      float sums[LANES] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      int i = 0;
      for (; i + LANES <= in; i += LANES) {
        for (int lane = 0; lane < LANES; ++lane) {
          sums[lane] += x_row[i + lane] * w_row[i + lane];
        }
      }
      float sum =
          ((sums[0] + sums[4]) + (sums[2] + sums[6])) + ((sums[1] + sums[5]) + (sums[3] + sums[7]));
      for (; i < in; ++i) {
        sum += x_row[i] * w_row[i];
      }
      y_row[o] = bias != nullptr ? sum + bias[o] : sum;
    }
  }
}

void transpose(const float* matrix, float* transposed, int rows, int cols) {
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      transposed[static_cast<std::size_t>(c) * rows + r] =
          matrix[static_cast<std::size_t>(r) * cols + c];
    }
  }
}

void linear_axpy(
    const float* x, const float* weight_t, const float* bias, float* y, int rows, int in, int out) {
  for (int r = 0; r < rows; ++r) {
    const float* x_row = x + static_cast<std::size_t>(r) * in;
    // Sin __restrict__ el compilador no sabe que la salida no se solapa con
    // los pesos y no puede vectorizar el lazo de adentro.
    float* __restrict__ y_row = y + static_cast<std::size_t>(r) * out;
    for (int o = 0; o < out; ++o) {
      y_row[o] = 0.f;
    }
    for (int i = 0; i < in; ++i) {
      const float input = x_row[i];
      const float* __restrict__ column = weight_t + static_cast<std::size_t>(i) * out;
      for (int o = 0; o < out; ++o) {
        y_row[o] += input * column[o];
      }
    }
    if (bias != nullptr) {
      for (int o = 0; o < out; ++o) {
        y_row[o] += bias[o];
      }
    }
  }
}

void linear_axpy_blocked(
    const float* x, const float* weight_t, const float* bias, float* y, int rows, int in, int out) {
  constexpr int BLOCK = 4;
  int r = 0;
  for (; r + BLOCK <= rows; r += BLOCK) {
    const float* x0 = x + static_cast<std::size_t>(r) * in;
    const float* x1 = x0 + in;
    const float* x2 = x1 + in;
    const float* x3 = x2 + in;
    float* __restrict__ y0 = y + static_cast<std::size_t>(r) * out;
    float* __restrict__ y1 = y0 + out;
    float* __restrict__ y2 = y1 + out;
    float* __restrict__ y3 = y2 + out;
    for (int o = 0; o < out; ++o) {
      y0[o] = 0.f;
      y1[o] = 0.f;
      y2[o] = 0.f;
      y3[o] = 0.f;
    }
    for (int i = 0; i < in; ++i) {
      const float a = x0[i];
      const float b = x1[i];
      const float c = x2[i];
      const float d = x3[i];
      const float* __restrict__ column = weight_t + static_cast<std::size_t>(i) * out;
      for (int o = 0; o < out; ++o) {
        const float w = column[o];
        y0[o] += a * w;
        y1[o] += b * w;
        y2[o] += c * w;
        y3[o] += d * w;
      }
    }
    if (bias != nullptr) {
      for (int o = 0; o < out; ++o) {
        y0[o] += bias[o];
        y1[o] += bias[o];
        y2[o] += bias[o];
        y3[o] += bias[o];
      }
    }
  }
  // Las filas que no completan un bloque, de a una.
  linear_axpy(x + static_cast<std::size_t>(r) * in,
              weight_t,
              bias,
              y + static_cast<std::size_t>(r) * out,
              rows - r,
              in,
              out);
}

namespace {

// linear_axpy y linear_axpy_blocked sobre una franja de las salidas: las filas
// de `weight_t` miden `weight_stride` y las de `y`, `y_stride`, que es mas que
// las `out` salidas de la franja.
//
// Repiten los lazos de esas dos funciones en vez de compartirlos. Cuando las
// cuatro usaban un mismo codigo, g++ 10.5 dejo de alinear el lazo de una fila
// de linear_axpy, aun con -falign-loops=64, y esa capa quedo 25 % mas lenta
// (docs/bitacora.md, entrada 10).
inline void axpy_rows(const float* x,
                      const float* weight_t,
                      int weight_stride,
                      const float* bias,
                      float* y,
                      int y_stride,
                      int rows,
                      int in,
                      int out) {
  for (int r = 0; r < rows; ++r) {
    const float* x_row = x + static_cast<std::size_t>(r) * in;
    // Sin __restrict__ el compilador no sabe que la salida no se solapa con
    // los pesos y no puede vectorizar el lazo de adentro.
    float* __restrict__ y_row = y + static_cast<std::size_t>(r) * y_stride;
    for (int o = 0; o < out; ++o) {
      y_row[o] = 0.f;
    }
    for (int i = 0; i < in; ++i) {
      const float input = x_row[i];
      const float* __restrict__ column = weight_t + static_cast<std::size_t>(i) * weight_stride;
      for (int o = 0; o < out; ++o) {
        y_row[o] += input * column[o];
      }
    }
    if (bias != nullptr) {
      for (int o = 0; o < out; ++o) {
        y_row[o] += bias[o];
      }
    }
  }
}

inline void axpy_rows_blocked(const float* x,
                              const float* weight_t,
                              int weight_stride,
                              const float* bias,
                              float* y,
                              int y_stride,
                              int rows,
                              int in,
                              int out) {
  constexpr int BLOCK = 4;
  int r = 0;
  for (; r + BLOCK <= rows; r += BLOCK) {
    const float* x0 = x + static_cast<std::size_t>(r) * in;
    const float* x1 = x0 + in;
    const float* x2 = x1 + in;
    const float* x3 = x2 + in;
    float* __restrict__ y0 = y + static_cast<std::size_t>(r) * y_stride;
    float* __restrict__ y1 = y0 + y_stride;
    float* __restrict__ y2 = y1 + y_stride;
    float* __restrict__ y3 = y2 + y_stride;
    for (int o = 0; o < out; ++o) {
      y0[o] = 0.f;
      y1[o] = 0.f;
      y2[o] = 0.f;
      y3[o] = 0.f;
    }
    for (int i = 0; i < in; ++i) {
      const float a = x0[i];
      const float b = x1[i];
      const float c = x2[i];
      const float d = x3[i];
      const float* __restrict__ column = weight_t + static_cast<std::size_t>(i) * weight_stride;
      for (int o = 0; o < out; ++o) {
        const float w = column[o];
        y0[o] += a * w;
        y1[o] += b * w;
        y2[o] += c * w;
        y3[o] += d * w;
      }
    }
    if (bias != nullptr) {
      for (int o = 0; o < out; ++o) {
        y0[o] += bias[o];
        y1[o] += bias[o];
        y2[o] += bias[o];
        y3[o] += bias[o];
      }
    }
  }
  // Las filas que no completan un bloque, de a una.
  axpy_rows(x + static_cast<std::size_t>(r) * in,
            weight_t,
            weight_stride,
            bias,
            y + static_cast<std::size_t>(r) * y_stride,
            y_stride,
            rows - r,
            in,
            out);
}

}

void linear_axpy_blocked_slice(const float* x,
                               const float* weight_t,
                               const float* bias,
                               float* y,
                               int rows,
                               int in,
                               int out,
                               int out_begin,
                               int out_end) {
  axpy_rows_blocked(x,
                    weight_t + out_begin,
                    out,
                    bias != nullptr ? bias + out_begin : nullptr,
                    y + out_begin,
                    out,
                    rows,
                    in,
                    out_end - out_begin);
}

void gelu(float* x, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) {
    x[i] = 0.5f * x[i] * (1.f + std::erf(x[i] * INV_SQRT_2));
  }
}

void add(float* y, const float* x, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) {
    y[i] += x[i];
  }
}

void causal_conv(const float* x,
                 const float* history,
                 const float* weight,
                 const float* bias,
                 float* y,
                 int rows,
                 int channels,
                 int width) {
  for (int t = 0; t < rows; ++t) {
    float* out = y + static_cast<std::size_t>(t) * channels;
    for (int c = 0; c < channels; ++c) {
      out[c] = bias[c];
    }
    for (int j = 0; j < width; ++j) {
      // La fila t - (width - 1) + j: si es negativa, todavia esta en `history`.
      const int source = t - (width - 1) + j;
      const float* in = source >= 0
                            ? x + static_cast<std::size_t>(source) * channels
                            : history + static_cast<std::size_t>(source + width - 1) * channels;
      for (int c = 0; c < channels; ++c) {
        out[c] += weight[static_cast<std::size_t>(c) * width + j] * in[c];
      }
    }
  }
}

void shift_history(float* history, const float* x, int rows, int channels, int width) {
  const int kept = width - 1;
  if (kept == 0) {
    return;
  }
  const std::size_t row_bytes = static_cast<std::size_t>(channels) * sizeof(float);
  if (rows >= kept) {
    std::memcpy(history, x + static_cast<std::size_t>(rows - kept) * channels, kept * row_bytes);
    return;
  }
  std::memmove(history,
               history + static_cast<std::size_t>(rows) * channels,
               static_cast<std::size_t>(kept - rows) * row_bytes);
  std::memcpy(history + static_cast<std::size_t>(kept - rows) * channels, x, rows * row_bytes);
}

void store_keys_values(const float* qkv,
                       float* keys,
                       float* values,
                       int rows,
                       int first_pos,
                       int n_heads,
                       int head_dim,
                       int capacity) {
  const int d_model = n_heads * head_dim;
  const std::size_t head_bytes = static_cast<std::size_t>(head_dim) * sizeof(float);
  for (int r = 0; r < rows; ++r) {
    const float* row = qkv + static_cast<std::size_t>(r) * 3 * d_model;
    for (int h = 0; h < n_heads; ++h) {
      const std::size_t slot =
          (static_cast<std::size_t>(h) * capacity + static_cast<std::size_t>(first_pos + r)) *
          head_dim;
      std::memcpy(keys + slot, row + d_model + h * head_dim, head_bytes);
      std::memcpy(values + slot, row + 2 * d_model + h * head_dim, head_bytes);
    }
  }
}

void attention(const float* queries,
               int query_stride,
               const float* keys,
               const float* values,
               float* out,
               int rows,
               int first_pos,
               int n_heads,
               int head_dim,
               int capacity,
               int window) {
  const float scale = 1.f / std::sqrt(static_cast<float>(head_dim));
  std::vector<float> scores(static_cast<std::size_t>(first_pos + rows));
  for (int r = 0; r < rows; ++r) {
    const int pos = first_pos + r;
    const int first_key = window > 0 ? std::max(0, pos - window + 1) : 0;
    for (int h = 0; h < n_heads; ++h) {
      const float* query = queries + static_cast<std::size_t>(r) * query_stride + h * head_dim;
      const float* head_keys = keys + static_cast<std::size_t>(h) * capacity * head_dim;
      const float* head_values = values + static_cast<std::size_t>(h) * capacity * head_dim;

      float highest = 0.f;
      for (int k = first_key; k <= pos; ++k) {
        const float* key = head_keys + static_cast<std::size_t>(k) * head_dim;
        float dot = 0.f;
        for (int j = 0; j < head_dim; ++j) {
          dot += query[j] * key[j];
        }
        scores[static_cast<std::size_t>(k)] = dot * scale;
        if (k == first_key || scores[static_cast<std::size_t>(k)] > highest) {
          highest = scores[static_cast<std::size_t>(k)];
        }
      }

      // Softmax restando el maximo, para que la exponencial no desborde.
      float total = 0.f;
      for (int k = first_key; k <= pos; ++k) {
        scores[static_cast<std::size_t>(k)] =
            std::exp(scores[static_cast<std::size_t>(k)] - highest);
        total += scores[static_cast<std::size_t>(k)];
      }

      float* mixed = out + static_cast<std::size_t>(r) * n_heads * head_dim + h * head_dim;
      for (int j = 0; j < head_dim; ++j) {
        mixed[j] = 0.f;
      }
      for (int k = first_key; k <= pos; ++k) {
        const float share = scores[static_cast<std::size_t>(k)] / total;
        const float* value = head_values + static_cast<std::size_t>(k) * head_dim;
        for (int j = 0; j < head_dim; ++j) {
          mixed[j] += share * value[j];
        }
      }
    }
  }
}

// Repite los lazos de `attention` en vez de compartirlos, por lo mismo que la
// franja de la capa lineal.
void attention_pairs(const float* queries,
                     int query_stride,
                     const float* keys,
                     const float* values,
                     float* out,
                     int rows,
                     int first_pos,
                     int n_heads,
                     int head_dim,
                     int capacity,
                     int window,
                     int first,
                     int step) {
  const float scale = 1.f / std::sqrt(static_cast<float>(head_dim));
  std::vector<float> scores(static_cast<std::size_t>(first_pos + rows));
  const int pairs = rows * n_heads;
  for (int pair = first; pair < pairs; pair += step) {
    const int r = pair / n_heads;
    const int h = pair % n_heads;
    const int pos = first_pos + r;
    const int first_key = window > 0 ? std::max(0, pos - window + 1) : 0;
    const float* query = queries + static_cast<std::size_t>(r) * query_stride + h * head_dim;
    const float* head_keys = keys + static_cast<std::size_t>(h) * capacity * head_dim;
    const float* head_values = values + static_cast<std::size_t>(h) * capacity * head_dim;

    float highest = 0.f;
    for (int k = first_key; k <= pos; ++k) {
      const float* key = head_keys + static_cast<std::size_t>(k) * head_dim;
      float dot = 0.f;
      for (int j = 0; j < head_dim; ++j) {
        dot += query[j] * key[j];
      }
      scores[static_cast<std::size_t>(k)] = dot * scale;
      if (k == first_key || scores[static_cast<std::size_t>(k)] > highest) {
        highest = scores[static_cast<std::size_t>(k)];
      }
    }

    // Softmax restando el maximo, para que la exponencial no desborde.
    float total = 0.f;
    for (int k = first_key; k <= pos; ++k) {
      scores[static_cast<std::size_t>(k)] = std::exp(scores[static_cast<std::size_t>(k)] - highest);
      total += scores[static_cast<std::size_t>(k)];
    }

    float* mixed = out + static_cast<std::size_t>(r) * n_heads * head_dim + h * head_dim;
    for (int j = 0; j < head_dim; ++j) {
      mixed[j] = 0.f;
    }
    for (int k = first_key; k <= pos; ++k) {
      const float share = scores[static_cast<std::size_t>(k)] / total;
      const float* value = head_values + static_cast<std::size_t>(k) * head_dim;
      for (int j = 0; j < head_dim; ++j) {
        mixed[j] += share * value[j];
      }
    }
  }
}

int argmax(const float* values, int count) {
  int best = 0;
  for (int i = 1; i < count; ++i) {
    if (values[i] > values[best]) {
      best = i;
    }
  }
  return best;
}

}
