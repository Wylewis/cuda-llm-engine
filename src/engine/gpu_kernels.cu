#include "src/engine/gpu_kernels.h"

#include <math.h>

#include <limits>
#include <stdexcept>

#include "cuda_compat.h"

namespace engine::gpu {

namespace {

// Ningun kernel depende de este tamano: cada hilo se ubica por thread_index().
// La emulacion usa un hilo de CPU por cada hilo del bloque, y con 256 sobre 16
// nucleos las pruebas tardan minutos: ahi los bloques son mas chicos.
constexpr unsigned BLOCK_THREADS = BY_BACKEND(256, 32);
constexpr float LAYERNORM_EPS = 1e-5f;
constexpr float INV_SQRT_2 = 0.70710678118654752440f;

// La salida que le toca a este hilo, con los hilos numerados de corrido a
// traves de los bloques. El ultimo bloque puede tener hilos de sobra: cada
// kernel descarta los que quedan mas alla de su ultima salida.
__device__ unsigned thread_index() {
  return blockIdx.x * blockDim.x + threadIdx.x;
}

__global__ void embed_kernel(const std::uint16_t* tokens,
                             int first_pos,
                             const float* tok_emb,
                             const float* pos_emb,
                             float* x,
                             int rows,
                             int width) {
  const unsigned index = thread_index();
  if (index >= static_cast<unsigned>(rows) * width) {
    return;
  }
  const unsigned r = index / width;
  const unsigned c = index % width;
  const float* token_row = tok_emb + static_cast<std::size_t>(tokens[r]) * width;
  const float* position_row = pos_emb + static_cast<std::size_t>(first_pos + r) * width;
  x[index] = token_row[c] + position_row[c];
}

__global__ void layer_norm_kernel(
    const float* x, const float* weight, const float* bias, float* y, int rows, int width) {
  const unsigned r = thread_index();
  if (r >= static_cast<unsigned>(rows)) {
    return;
  }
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
  const float scale = 1.f / sqrtf(squares / static_cast<float>(width) + LAYERNORM_EPS);
  for (int c = 0; c < width; ++c) {
    out[c] = (in[c] - mean) * scale * weight[c] + bias[c];
  }
}

__global__ void linear_kernel(
    const float* x, const float* weight, const float* bias, float* y, int rows, int in, int out) {
  const unsigned index = thread_index();
  if (index >= static_cast<unsigned>(rows) * out) {
    return;
  }
  const unsigned r = index / out;
  const unsigned o = index % out;
  const float* x_row = x + static_cast<std::size_t>(r) * in;
  const float* w_row = weight + static_cast<std::size_t>(o) * in;
  float sum = 0.f;
  for (int i = 0; i < in; ++i) {
    sum += x_row[i] * w_row[i];
  }
  y[index] = bias != nullptr ? sum + bias[o] : sum;
}

__global__ void gelu_kernel(const float* x, float* y, unsigned count) {
  const unsigned index = thread_index();
  if (index >= count) {
    return;
  }
  y[index] = 0.5f * x[index] * (1.f + erff(x[index] * INV_SQRT_2));
}

__global__ void add_kernel(float* y, const float* x, unsigned count) {
  const unsigned index = thread_index();
  if (index >= count) {
    return;
  }
  y[index] += x[index];
}

__global__ void causal_conv_kernel(const float* x,
                                   const float* history,
                                   const float* weight,
                                   const float* bias,
                                   float* y,
                                   int rows,
                                   int channels,
                                   int width) {
  const unsigned index = thread_index();
  if (index >= static_cast<unsigned>(rows) * channels) {
    return;
  }
  const int t = static_cast<int>(index / channels);
  const unsigned c = index % channels;
  const float* filter = weight + static_cast<std::size_t>(c) * width;
  float sum = bias[c];
  for (int j = 0; j < width; ++j) {
    // La fila t - (width - 1) + j: si es negativa, todavia esta en `history`.
    const int source = t - (width - 1) + j;
    const float* in = source >= 0
                          ? x + static_cast<std::size_t>(source) * channels
                          : history + static_cast<std::size_t>(source + width - 1) * channels;
    sum += filter[j] * in[c];
  }
  y[index] = sum;
}

__global__ void shift_history_kernel(
    const float* previous, const float* x, float* history, int rows, int channels, int width) {
  const unsigned c = thread_index();
  if (c >= static_cast<unsigned>(channels)) {
    return;
  }
  const int kept = width - 1;
  for (int i = 0; i < kept; ++i) {
    const int source = i + rows;
    history[static_cast<std::size_t>(i) * channels + c] =
        source < kept ? previous[static_cast<std::size_t>(source) * channels + c]
                      : x[static_cast<std::size_t>(source - kept) * channels + c];
  }
}

__global__ void store_keys_values_kernel(const float* qkv,
                                         float* keys,
                                         float* values,
                                         int rows,
                                         int first_pos,
                                         int n_heads,
                                         int head_dim,
                                         int capacity) {
  const unsigned index = thread_index();
  const unsigned d_model = n_heads * head_dim;
  if (index >= rows * 2 * d_model) {
    return;
  }
  const unsigned r = index / (2 * d_model);
  const unsigned c = index % (2 * d_model);
  const unsigned h = c % d_model / head_dim;
  const unsigned j = c % head_dim;
  const std::size_t slot =
      (static_cast<std::size_t>(h) * capacity + (first_pos + r)) * head_dim + j;
  // Las columnas de qkv son las de q, las de k y las de v.
  const float value = qkv[static_cast<std::size_t>(r) * 3 * d_model + d_model + c];
  (c < d_model ? keys : values)[slot] = value;
}

// La primera clave que atiende la consulta de la posicion `pos`.
__device__ int first_attended(int pos, int window) {
  return window > 0 ? imax(0, pos - window + 1) : 0;
}

__global__ void attention_scores_kernel(const float* queries,
                                        int query_stride,
                                        const float* keys,
                                        float* scores,
                                        int rows,
                                        int first_pos,
                                        int n_heads,
                                        int head_dim,
                                        int capacity,
                                        int window,
                                        float scale) {
  const unsigned index = thread_index();
  const unsigned columns = first_pos + rows;
  if (index >= rows * n_heads * columns) {
    return;
  }
  const unsigned pair = index / columns;
  const int k = static_cast<int>(index % columns);
  const unsigned r = pair / n_heads;
  const unsigned h = pair % n_heads;
  const int pos = first_pos + static_cast<int>(r);
  if (k > pos || k < first_attended(pos, window)) {
    return;
  }
  const float* query = queries + static_cast<std::size_t>(r) * query_stride + h * head_dim;
  const float* key = keys + (static_cast<std::size_t>(h) * capacity + k) * head_dim;
  float dot = 0.f;
  for (int j = 0; j < head_dim; ++j) {
    dot += query[j] * key[j];
  }
  scores[index] = dot * scale;
}

__global__ void attention_softmax_kernel(
    float* scores, int rows, int first_pos, int n_heads, int window) {
  const unsigned pair = thread_index();
  if (pair >= static_cast<unsigned>(rows) * n_heads) {
    return;
  }
  const int pos = first_pos + static_cast<int>(pair / n_heads);
  const int first_key = first_attended(pos, window);
  float* row = scores + static_cast<std::size_t>(pair) * (first_pos + rows);
  float highest = row[first_key];
  for (int k = first_key + 1; k <= pos; ++k) {
    if (row[k] > highest) {
      highest = row[k];
    }
  }
  // Restando el maximo, para que la exponencial no desborde.
  float total = 0.f;
  for (int k = first_key; k <= pos; ++k) {
    const float share = expf(row[k] - highest);
    row[k] = share;
    total += share;
  }
  for (int k = first_key; k <= pos; ++k) {
    row[k] /= total;
  }
}

__global__ void attention_mix_kernel(const float* scores,
                                     const float* values,
                                     float* out,
                                     int rows,
                                     int first_pos,
                                     int n_heads,
                                     int head_dim,
                                     int capacity,
                                     int window) {
  const unsigned index = thread_index();
  const unsigned d_model = n_heads * head_dim;
  if (index >= rows * d_model) {
    return;
  }
  const unsigned r = index / d_model;
  const unsigned h = index % d_model / head_dim;
  const unsigned j = index % head_dim;
  const int pos = first_pos + static_cast<int>(r);
  const float* row = scores + (static_cast<std::size_t>(r) * n_heads + h) * (first_pos + rows);
  const float* column = values + static_cast<std::size_t>(h) * capacity * head_dim + j;
  float sum = 0.f;
  for (int k = first_attended(pos, window); k <= pos; ++k) {
    sum += row[k] * column[static_cast<std::size_t>(k) * head_dim];
  }
  out[index] = sum;
}

// Lanza `kernel` con `count` hilos, en bloques de BLOCK_THREADS. Con cero no
// lanza nada: una grilla sin bloques no es valida.
template <class Kernel, class... Args>
void launch_threads(std::size_t count, Kernel kernel, Args... args) {
  if (count == 0) {
    return;
  }
  if (count > std::numeric_limits<unsigned>::max() - BLOCK_THREADS) {
    throw std::length_error("la operacion necesita mas hilos que los que numeran 32 bits");
  }
  launch(kernel,
         dim3(cdiv(static_cast<unsigned>(count), BLOCK_THREADS)),
         dim3(BLOCK_THREADS),
         args...);
  CHECK(cudaGetLastError());
}

std::size_t cells(int rows, int width) {
  return static_cast<std::size_t>(rows) * static_cast<std::size_t>(width);
}

}

void embed(const std::uint16_t* tokens,
           int first_pos,
           const float* tok_emb,
           const float* pos_emb,
           float* x,
           int rows,
           int width) {
  launch_threads(
      cells(rows, width), embed_kernel, tokens, first_pos, tok_emb, pos_emb, x, rows, width);
}

void layer_norm(
    const float* x, const float* weight, const float* bias, float* y, int rows, int width) {
  launch_threads(
      static_cast<std::size_t>(rows), layer_norm_kernel, x, weight, bias, y, rows, width);
}

void linear(
    const float* x, const float* weight, const float* bias, float* y, int rows, int in, int out) {
  launch_threads(cells(rows, out), linear_kernel, x, weight, bias, y, rows, in, out);
}

void gelu(const float* x, float* y, std::size_t count) {
  launch_threads(count, gelu_kernel, x, y, static_cast<unsigned>(count));
}

void add(float* y, const float* x, std::size_t count) {
  launch_threads(count, add_kernel, y, x, static_cast<unsigned>(count));
}

void causal_conv(const float* x,
                 const float* history,
                 const float* weight,
                 const float* bias,
                 float* y,
                 int rows,
                 int channels,
                 int width) {
  launch_threads(cells(rows, channels),
                 causal_conv_kernel,
                 x,
                 history,
                 weight,
                 bias,
                 y,
                 rows,
                 channels,
                 width);
}

void shift_history(
    const float* previous, const float* x, float* history, int rows, int channels, int width) {
  if (width > 1) {
    launch_threads(static_cast<std::size_t>(channels),
                   shift_history_kernel,
                   previous,
                   x,
                   history,
                   rows,
                   channels,
                   width);
  }
}

void store_keys_values(const float* qkv,
                       float* keys,
                       float* values,
                       int rows,
                       int first_pos,
                       int n_heads,
                       int head_dim,
                       int capacity) {
  launch_threads(2 * cells(rows, n_heads * head_dim),
                 store_keys_values_kernel,
                 qkv,
                 keys,
                 values,
                 rows,
                 first_pos,
                 n_heads,
                 head_dim,
                 capacity);
}

std::size_t attention_scores_size(int rows, int first_pos, int n_heads) {
  return cells(rows, n_heads) * static_cast<std::size_t>(first_pos + rows);
}

void attention_scores(const float* queries,
                      int query_stride,
                      const float* keys,
                      float* scores,
                      int rows,
                      int first_pos,
                      int n_heads,
                      int head_dim,
                      int capacity,
                      int window) {
  launch_threads(attention_scores_size(rows, first_pos, n_heads),
                 attention_scores_kernel,
                 queries,
                 query_stride,
                 keys,
                 scores,
                 rows,
                 first_pos,
                 n_heads,
                 head_dim,
                 capacity,
                 window,
                 1.f / sqrtf(static_cast<float>(head_dim)));
}

void attention_softmax(float* scores, int rows, int first_pos, int n_heads, int window) {
  launch_threads(
      cells(rows, n_heads), attention_softmax_kernel, scores, rows, first_pos, n_heads, window);
}

void attention_mix(const float* scores,
                   const float* values,
                   float* out,
                   int rows,
                   int first_pos,
                   int n_heads,
                   int head_dim,
                   int capacity,
                   int window) {
  launch_threads(cells(rows, n_heads * head_dim),
                 attention_mix_kernel,
                 scores,
                 values,
                 out,
                 rows,
                 first_pos,
                 n_heads,
                 head_dim,
                 capacity,
                 window);
}

void attention(const float* queries,
               int query_stride,
               const float* keys,
               const float* values,
               float* scores,
               float* out,
               int rows,
               int first_pos,
               int n_heads,
               int head_dim,
               int capacity,
               int window) {
  attention_scores(
      queries, query_stride, keys, scores, rows, first_pos, n_heads, head_dim, capacity, window);
  attention_softmax(scores, rows, first_pos, n_heads, window);
  attention_mix(scores, values, out, rows, first_pos, n_heads, head_dim, capacity, window);
}

}
