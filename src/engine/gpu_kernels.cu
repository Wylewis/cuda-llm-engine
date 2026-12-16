#include "src/engine/gpu_kernels.h"

#include <math.h>

#include <limits>
#include <stdexcept>

#include "cuda_compat.h"

namespace engine::gpu {

namespace {

constexpr unsigned BLOCK_THREADS = 256;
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

}
