#include "src/engine/gpu_opt_kernels.h"

#include <math.h>

#include <cstddef>
#include <stdexcept>

#include "cuda_compat.h"

namespace engine::gpu::opt {

namespace {

// Hilos por warp. Para nvcc, warpSize es una variable y no una constante.
constexpr int LANES = 32;
// La emulacion usa un hilo de CPU por cada hilo del bloque: ahi los bloques son
// mas chicos. Los kernels se escriben con estas constantes y no dependen de
// cuanto valgan.
constexpr int WARPS_PER_BLOCK = BY_BACKEND(8, 1);
constexpr int TILE = BY_BACKEND(16, 4);  // hilos por lado de un bloque cuadrado
constexpr int REGISTERS = 4;             // salidas por lado que acumula un hilo
constexpr int DEPTH = 32;                // entradas que se traen por tanda

constexpr float LAYERNORM_EPS = 1e-5f;
constexpr float INV_SQRT_2 = 0.70710678118654752440f;

// Deja `value` en `y` como pide `finish`.
__device__ void finish_output(float* y, float value, Finish finish) {
  if (finish == Finish::Add) {
    *y += value;
  } else if (finish == Finish::Gelu) {
    *y = 0.5f * value * (1.f + erff(value * INV_SQRT_2));
  } else {
    *y = value;
  }
}

// La suma de los 32 hilos, en todos ellos.
__device__ float warp_sum_everywhere(float value) {
  for (int mask = 1; mask < LANES; mask *= 2) {
    value += __shfl_xor_sync(0xffffffffu, value, mask);
  }
  return value;
}

__device__ float warp_sum(float value) {
  for (int offset = LANES / 2; offset > 0; offset /= 2) {
    value += __shfl_down_sync(0xffffffffu, value, offset);
  }
  return value;  // solo el hilo 0 del warp tiene la suma completa
}

__global__ void linear_warp_kernel(const float* x,
                                   const float* weight,
                                   const float* bias,
                                   float* y,
                                   int rows,
                                   int in,
                                   int out,
                                   Finish finish) {
  const unsigned index = blockIdx.x * (blockDim.x / LANES) + threadIdx.x / LANES;
  const int lane = static_cast<int>(threadIdx.x % LANES);
  if (index >= static_cast<unsigned>(rows) * out) {
    return;
  }
  const unsigned r = index / out;
  const unsigned o = index % out;
  const float* x_row = x + static_cast<std::size_t>(r) * in;
  const float* w_row = weight + static_cast<std::size_t>(o) * in;
  float sum = 0.f;
  for (int i = lane; i < in; i += LANES) {
    sum += x_row[i] * w_row[i];
  }
  sum = warp_sum(sum);
  if (lane == 0) {
    finish_output(y + index, bias != nullptr ? sum + bias[o] : sum, finish);
  }
}

// Trae a `tile`, de [Side][DEPTH], las columnas depth .. depth + DEPTH - 1 de
// las filas first .. first + Side - 1 de `matrix`, de [count x in]. Se reparten
// entre todos los hilos del bloque de modo que los de un warp lean valores
// seguidos. Lo que cae fuera de la matriz va en cero.
template <int Side>
__device__ void load_tile(
    float (&tile)[Side][DEPTH], const float* matrix, int first, int count, int depth, int in) {
  const int threads = static_cast<int>(blockDim.x * blockDim.y);
  for (int e = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x); e < Side * DEPTH;
       e += threads) {
    const int row = first + e / DEPTH;
    const int column = depth + e % DEPTH;
    tile[e / DEPTH][e % DEPTH] =
        row < count && column < in ? matrix[static_cast<std::size_t>(row) * in + column] : 0.f;
  }
}

// Con Registers = 1 es el paso 2 y con 4, el 3. Cada hilo calcula las salidas
// de Registers filas por Registers columnas.
template <int Registers>
__global__ void linear_tile_kernel(const float* x,
                                   const float* weight,
                                   const float* bias,
                                   float* y,
                                   int rows,
                                   int in,
                                   int out,
                                   Finish finish) {
  constexpr int SIDE = TILE * Registers;
  __shared__ float x_tile[SIDE][DEPTH];
  __shared__ float w_tile[SIDE][DEPTH];
  const int first_row = static_cast<int>(blockIdx.y) * SIDE;
  const int first_out = static_cast<int>(blockIdx.x) * SIDE;
  const int my_row = static_cast<int>(threadIdx.y) * Registers;
  const int my_out = static_cast<int>(threadIdx.x) * Registers;
  float sums[Registers][Registers];
  for (int a = 0; a < Registers; ++a) {
    for (int b = 0; b < Registers; ++b) {
      sums[a][b] = 0.f;
    }
  }
  for (int depth = 0; depth < in; depth += DEPTH) {
    load_tile<SIDE>(x_tile, x, first_row, rows, depth, in);
    load_tile<SIDE>(w_tile, weight, first_out, out, depth, in);
    __syncthreads();
    for (int k = 0; k < DEPTH; ++k) {
      float inputs[Registers];
      float weights[Registers];
      for (int a = 0; a < Registers; ++a) {
        inputs[a] = x_tile[my_row + a][k];
        weights[a] = w_tile[my_out + a][k];
      }
      for (int a = 0; a < Registers; ++a) {
        for (int b = 0; b < Registers; ++b) {
          sums[a][b] += inputs[a] * weights[b];
        }
      }
    }
    __syncthreads();
  }
  for (int a = 0; a < Registers; ++a) {
    for (int b = 0; b < Registers; ++b) {
      const int r = first_row + my_row + a;
      const int o = first_out + my_out + b;
      if (r < rows && o < out) {
        finish_output(y + static_cast<std::size_t>(r) * out + o,
                      bias != nullptr ? sums[a][b] + bias[o] : sums[a][b],
                      finish);
      }
    }
  }
}

template <int Registers>
void launch_tiles(const float* x,
                  const float* weight,
                  const float* bias,
                  float* y,
                  int rows,
                  int in,
                  int out,
                  Finish finish) {
  if (rows == 0 || out == 0) {
    return;
  }
  constexpr unsigned SIDE = TILE * Registers;
  launch(linear_tile_kernel<Registers>,
         dim3(cdiv(out, SIDE), cdiv(rows, SIDE)),
         dim3(TILE, TILE),
         x,
         weight,
         bias,
         y,
         rows,
         in,
         out,
         finish);
  CHECK(cudaGetLastError());
}

}

void linear_warp(const float* x,
                 const float* weight,
                 const float* bias,
                 float* y,
                 int rows,
                 int in,
                 int out,
                 Finish finish) {
  if (rows == 0 || out == 0) {
    return;
  }
  launch(linear_warp_kernel,
         dim3(cdiv(static_cast<unsigned>(rows) * out, WARPS_PER_BLOCK)),
         dim3(WARPS_PER_BLOCK * LANES),
         x,
         weight,
         bias,
         y,
         rows,
         in,
         out,
         finish);
  CHECK(cudaGetLastError());
}

void linear_tiled(const float* x,
                  const float* weight,
                  const float* bias,
                  float* y,
                  int rows,
                  int in,
                  int out,
                  Finish finish) {
  launch_tiles<1>(x, weight, bias, y, rows, in, out, finish);
}

void linear_registers(const float* x,
                      const float* weight,
                      const float* bias,
                      float* y,
                      int rows,
                      int in,
                      int out,
                      Finish finish) {
  launch_tiles<REGISTERS>(x, weight, bias, y, rows, in, out, finish);
}

void linear(const float* x,
            const float* weight,
            const float* bias,
            float* y,
            int rows,
            int in,
            int out,
            Finish finish) {
  // Con pocas salidas los cuadrados de 64 x 64 no alcanzan a ocupar la tarjeta
  // y manda lo que tarda cada hilo en recorrer las entradas. El limite es el
  // cruce medido en la entrada 14 de la bitacora, con capas de 256 a 4096
  // salidas. En la emulacion el kernel por warps es lo mas lento: ahi se usa
  // solo con una fila.
  constexpr long FEW_OUTPUTS = BY_BACKEND(55000, 0);
  if (rows == 1 || static_cast<long>(rows) * out < FEW_OUTPUTS) {
    linear_warp(x, weight, bias, y, rows, in, out, finish);
  } else {
    linear_registers(x, weight, bias, y, rows, in, out, finish);
  }
}

namespace {

__global__ void layer_norm_kernel(
    const float* x, const float* weight, const float* bias, float* y, int rows, int width) {
  const unsigned r = blockIdx.x * (blockDim.x / LANES) + threadIdx.x / LANES;
  const int lane = static_cast<int>(threadIdx.x % LANES);
  if (r >= static_cast<unsigned>(rows)) {
    return;
  }
  const float* in = x + static_cast<std::size_t>(r) * width;
  float* out = y + static_cast<std::size_t>(r) * width;
  float sum = 0.f;
  for (int c = lane; c < width; c += LANES) {
    sum += in[c];
  }
  const float mean = warp_sum_everywhere(sum) / static_cast<float>(width);
  float squares = 0.f;
  for (int c = lane; c < width; c += LANES) {
    const float centered = in[c] - mean;
    squares += centered * centered;
  }
  const float variance = warp_sum_everywhere(squares) / static_cast<float>(width);
  const float scale = 1.f / sqrtf(variance + LAYERNORM_EPS);
  for (int c = lane; c < width; c += LANES) {
    out[c] = (in[c] - mean) * scale * weight[c] + bias[c];
  }
}

__global__ void causal_conv_add_kernel(const float* x,
                                       const float* history,
                                       const float* weight,
                                       const float* bias,
                                       float* y,
                                       int rows,
                                       int channels,
                                       int width) {
  const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= static_cast<unsigned>(rows) * channels) {
    return;
  }
  const int t = static_cast<int>(index / channels);
  const unsigned c = index % channels;
  const float* filter = weight + static_cast<std::size_t>(c) * width;
  float sum = bias[c];
  for (int j = 0; j < width; ++j) {
    const int source = t - (width - 1) + j;
    const float* in = source >= 0
                          ? x + static_cast<std::size_t>(source) * channels
                          : history + static_cast<std::size_t>(source + width - 1) * channels;
    sum += filter[j] * in[c];
  }
  y[index] += sum;
}

// En cuantos warps reparte attention_split las claves de una consulta.
constexpr int SPLIT_WARPS = BY_BACKEND(8, 2);

// El softmax sobre la marcha de un warp, que atiende con una consulta a las
// claves que le van dando. Cada hilo tiene las columnas lane, lane + 32... de
// la cabeza, que son hasta Columns. Es un parametro de la plantilla para que
// `mixed` quede en registros: con un largo que se sepa recien al ejecutar, el
// compilador lo pondria en memoria.
template <int Columns>
struct RunningAttention {
  float highest;         // el mayor puntaje visto
  float total;           // la suma de exp(puntaje - highest)
  float mixed[Columns];  // la de esas partes por el valor de su clave

  __device__ RunningAttention() : highest(-INFINITY), total(0.f) {
    for (float& value : mixed) {
      value = 0.f;
    }
  }

  // Lo acumulado, relativo a un maximo mas alto.

  __device__ void rescale_to(float new_highest) {
    const float factor = expf(highest - new_highest);
    total *= factor;
    for (float& value : mixed) {
      value *= factor;
    }
    highest = new_highest;
  }

  __device__ void attend(const float* query,
                         const float* key,
                         const float* value,
                         int lane,
                         int head_dim,
                         float scale) {
    float dot = 0.f;
    for (int i = 0; i < Columns; ++i) {
      const int j = lane + i * LANES;
      if (j < head_dim) {
        dot += query[j] * key[j];
      }
    }
    const float score = warp_sum_everywhere(dot) * scale;
    if (score > highest) {
      rescale_to(score);
    }
    const float part = expf(score - highest);
    total += part;
    for (int i = 0; i < Columns; ++i) {
      const int j = lane + i * LANES;
      if (j < head_dim) {
        mixed[i] += part * value[j];
      }
    }
  }
};

__device__ int first_attended(int pos, int window) {
  return window > 0 ? imax(0, pos - window + 1) : 0;
}

template <int Columns>
__global__ void attention_fused_kernel(const float* queries,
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
                                       float scale) {
  // Un bloque por cabeza y grupo de consultas seguidas.
  const int h = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y * (blockDim.x / LANES) + threadIdx.x / LANES);
  const int lane = static_cast<int>(threadIdx.x % LANES);
  if (r >= rows) {
    return;
  }
  const int pos = first_pos + r;
  const float* query = queries + static_cast<std::size_t>(r) * query_stride + h * head_dim;
  const float* head_keys = keys + static_cast<std::size_t>(h) * capacity * head_dim;
  const float* head_values = values + static_cast<std::size_t>(h) * capacity * head_dim;
  RunningAttention<Columns> running;
  for (int k = first_attended(pos, window); k <= pos; ++k) {
    const std::size_t row = static_cast<std::size_t>(k) * head_dim;
    running.attend(query, head_keys + row, head_values + row, lane, head_dim, scale);
  }
  float* mixed = out + static_cast<std::size_t>(r) * n_heads * head_dim + h * head_dim;
  for (int i = 0; i < Columns; ++i) {
    const int j = lane + i * LANES;
    if (j < head_dim) {
      mixed[j] = running.mixed[i] / running.total;
    }
  }
}

template <int Columns>
__global__ void attention_split_kernel(const float* queries,
                                       int query_stride,
                                       const float* keys,
                                       const float* values,
                                       float* out,
                                       int /*rows*/,
                                       int first_pos,
                                       int n_heads,
                                       int head_dim,
                                       int capacity,
                                       int window,
                                       float scale) {
  __shared__ float highest[SPLIT_WARPS];
  __shared__ float total[SPLIT_WARPS];
  __shared__ float partial[SPLIT_WARPS][Columns * LANES];
  const int h = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);

  const int warp = static_cast<int>(threadIdx.x) / LANES;
  const int lane = static_cast<int>(threadIdx.x) % LANES;
  const int pos = first_pos + r;
  const float* query = queries + static_cast<std::size_t>(r) * query_stride + h * head_dim;
  const float* head_keys = keys + static_cast<std::size_t>(h) * capacity * head_dim;
  const float* head_values = values + static_cast<std::size_t>(h) * capacity * head_dim;
  RunningAttention<Columns> running;
  for (int k = first_attended(pos, window) + warp; k <= pos; k += SPLIT_WARPS) {
    const std::size_t row = static_cast<std::size_t>(k) * head_dim;
    running.attend(query, head_keys + row, head_values + row, lane, head_dim, scale);
  }
  if (lane == 0) {
    highest[warp] = running.highest;
    total[warp] = running.total;
  }
  for (int i = 0; i < Columns; ++i) {
    partial[warp][lane + i * LANES] = running.mixed[i];
  }
  __syncthreads();

  // Junta lo de todos los warps. Cada hilo escribe una columna de la salida; un
  // warp que no atendio ninguna clave tiene -infinito y no pesa nada.
  const int j = static_cast<int>(threadIdx.x);
  if (j >= head_dim) {
    return;
  }
  float top = highest[0];
  for (int w = 1; w < SPLIT_WARPS; ++w) {
    top = fmaxf_(top, highest[w]);
  }
  float all = 0.f;
  float mixed = 0.f;
  for (int w = 0; w < SPLIT_WARPS; ++w) {
    const float factor = expf(highest[w] - top);
    all += factor * total[w];
    mixed += factor * partial[w][j];
  }
  out[static_cast<std::size_t>(r) * n_heads * head_dim + h * head_dim + j] = mixed / all;
}

// Cuantas columnas de la cabeza le tocan a cada hilo de un warp: 1, 2 o 4, las
// versiones que hay de cada kernel. Los modelos del enunciado usan 2.
int lane_columns(int head_dim) {
  const int limit = imin(4, SPLIT_WARPS);
  for (int columns = 1; columns <= limit; columns *= 2) {
    if (head_dim <= columns * LANES) {
      return columns;
    }
  }
  throw std::invalid_argument("la atencion optimizada no admite cabezas tan anchas");
}

// Lanza uno de los dos kernels de atencion, con `blocks` bloques por cabeza.
template <class Kernel, class... Args>
void launch_attention(
    Kernel kernel, unsigned blocks, int threads, int n_heads, int head_dim, Args... args) {
  if (blocks == 0) {
    return;
  }
  launch(kernel,
         dim3(n_heads, blocks),
         dim3(threads),
         args...,
         1.f / sqrtf(static_cast<float>(head_dim)));
  CHECK(cudaGetLastError());
}

}

void layer_norm(
    const float* x, const float* weight, const float* bias, float* y, int rows, int width) {
  if (rows == 0) {
    return;
  }
  launch(layer_norm_kernel,
         dim3(cdiv(rows, WARPS_PER_BLOCK)),
         dim3(WARPS_PER_BLOCK * LANES),
         x,
         weight,
         bias,
         y,
         rows,
         width);
  CHECK(cudaGetLastError());
}

void causal_conv_add(const float* x,
                     const float* history,
                     const float* weight,
                     const float* bias,
                     float* y,
                     int rows,
                     int channels,
                     int width) {
  if (rows == 0 || channels == 0) {
    return;
  }
  constexpr unsigned THREADS = WARPS_PER_BLOCK * LANES;
  launch(causal_conv_add_kernel,
         dim3(cdiv(static_cast<unsigned>(rows) * channels, THREADS)),
         dim3(THREADS),
         x,
         history,
         weight,
         bias,
         y,
         rows,
         channels,
         width);
  CHECK(cudaGetLastError());
}

void attention_fused(const float* queries,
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
  const int columns = lane_columns(head_dim);
  const auto kernel = columns == 1   ? attention_fused_kernel<1>
                      : columns == 2 ? attention_fused_kernel<2>
                                     : attention_fused_kernel<4>;
  launch_attention(kernel,
                   cdiv(rows, WARPS_PER_BLOCK),
                   WARPS_PER_BLOCK * LANES,
                   n_heads,
                   head_dim,
                   queries,
                   query_stride,
                   keys,
                   values,
                   out,
                   rows,
                   first_pos,
                   n_heads,
                   head_dim,
                   capacity,
                   window);
}

void attention_split(const float* queries,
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
  // Cada columna de la salida la escribe un hilo: no puede haber mas columnas
  // que hilos.
  constexpr int THREADS = SPLIT_WARPS * LANES;
  const int columns = lane_columns(head_dim);
  const auto kernel = columns == 1   ? attention_split_kernel<1>
                      : columns == 2 ? attention_split_kernel<2>
                                     : attention_split_kernel<4>;
  launch_attention(kernel,
                   static_cast<unsigned>(rows),
                   THREADS,
                   n_heads,
                   head_dim,
                   queries,
                   query_stride,
                   keys,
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
               float* out,
               int rows,
               int first_pos,
               int n_heads,
               int head_dim,
               int capacity,
               int window) {
  // El cruce medido en la entrada 15 de la bitacora, con 4 y con 16 cabezas.
  constexpr int FEW_PAIRS = 2048;
  const auto kernel = rows * n_heads <= FEW_PAIRS ? attention_split : attention_fused;
  kernel(queries,
         query_stride,
         keys,
         values,
         out,
         rows,
         first_pos,
         n_heads,
         head_dim,
         capacity,
         window);
}

}
