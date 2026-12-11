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
