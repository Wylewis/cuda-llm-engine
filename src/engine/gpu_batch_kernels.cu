#include "src/engine/gpu_batch_kernels.h"

#include "cuda_compat.h"
#include "src/engine/gpu_device.h"

namespace engine::gpu::batch {

namespace {

constexpr unsigned BLOCK_THREADS = BY_BACKEND(256, 32);

__device__ unsigned thread_index() {
  return blockIdx.x * blockDim.x + threadIdx.x;
}

__global__ void embed_kernel(
    const Row* rows, const float* tok_emb, const float* pos_emb, float* x, int count, int width) {
  const unsigned index = thread_index();
  if (index >= static_cast<unsigned>(count) * width) {
    return;
  }
  const Row& row = rows[index / width];
  const unsigned c = index % width;
  x[index] = tok_emb[static_cast<std::size_t>(row.token) * width + c] +
             pos_emb[static_cast<std::size_t>(row.pos) * width + c];
}

__global__ void causal_conv_add_kernel(const Row* rows,
                                       std::size_t history_offset,
                                       const float* x,
                                       const float* weight,
                                       const float* bias,
                                       float* y,
                                       int count,
                                       int channels,
                                       int width) {
  const unsigned index = thread_index();
  if (index >= static_cast<unsigned>(count) * channels) {
    return;
  }
  const Row& row = rows[index / channels];
  const unsigned c = index % channels;
  const float* filter = weight + static_cast<std::size_t>(c) * width;
  float* history = row.cache + history_offset + c;
  float sum = bias[c];
  for (int j = 0; j < width - 1; ++j) {
    // Al empezar una secuencia no hay filas anteriores, aunque el cache tenga
    // las de otra.
    const float previous = row.pos == 0 ? 0.f : history[static_cast<std::size_t>(j) * channels];
    sum += filter[j] * previous;
    if (j > 0) {
      history[static_cast<std::size_t>(j - 1) * channels] = previous;
    }
  }
  sum += filter[width - 1] * x[index];
  if (width > 1) {
    history[static_cast<std::size_t>(width - 2) * channels] = x[index];
  }
  y[index] += sum;
}

__global__ void store_keys_values_kernel(const Row* rows,
                                         std::size_t layer_offset,
                                         std::size_t kv_size,
                                         const float* qkv,
                                         int count,
                                         int n_heads,
                                         int head_dim,
                                         int capacity) {
  const unsigned index = thread_index();
  const unsigned d_model = n_heads * head_dim;
  if (index >= count * 2 * d_model) {
    return;
  }
  const unsigned r = index / (2 * d_model);
  const unsigned c = index % (2 * d_model);
  const unsigned h = c % d_model / head_dim;
  const Row& row = rows[r];
  const std::size_t slot =
      (static_cast<std::size_t>(h) * capacity + row.pos) * head_dim + c % head_dim;
  row.cache[layer_offset + (c < d_model ? 0 : kv_size) + slot] =
      qkv[static_cast<std::size_t>(r) * 3 * d_model + d_model + c];
}

template <int Columns>
__global__ void attention_kernel(const Row* rows,
                                 std::size_t layer_offset,
                                 std::size_t kv_size,
                                 const float* queries,
                                 int query_stride,
                                 float* out,
                                 int n_heads,
                                 int head_dim,
                                 int capacity,
                                 int window,
                                 float scale) {
  __shared__ SplitAttention<Columns> shared;
  const int h = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  const int warp = static_cast<int>(threadIdx.x) / LANES;
  const int lane = static_cast<int>(threadIdx.x) % LANES;
  const Row& row = rows[r];
  const float* query = queries + static_cast<std::size_t>(r) * query_stride + h * head_dim;
  const float* keys = row.cache + layer_offset + static_cast<std::size_t>(h) * capacity * head_dim;
  const float* values = keys + kv_size;
  RunningAttention<Columns> running;
  for (int k = first_attended(row.pos, window) + warp; k <= row.pos; k += SPLIT_WARPS) {
    const std::size_t at = static_cast<std::size_t>(k) * head_dim;
    running.attend(query, keys + at, values + at, lane, head_dim, scale);
  }
  merge_split(shared,
              running,
              out + static_cast<std::size_t>(r) * n_heads * head_dim + h * head_dim,
              head_dim);
}

template <class Kernel, class... Args>
void launch_threads(unsigned count, Kernel kernel, Args... args) {
  if (count > 0) {
    launch(kernel, dim3(cdiv(count, BLOCK_THREADS)), dim3(BLOCK_THREADS), args...);
    CHECK(cudaGetLastError());
  }
}

}

void embed(
    const Row* rows, const float* tok_emb, const float* pos_emb, float* x, int count, int width) {
  launch_threads(
      static_cast<unsigned>(count) * width, embed_kernel, rows, tok_emb, pos_emb, x, count, width);
}

void causal_conv_add(const Row* rows,
                     CacheLayout layout,
                     int layer,
                     const float* x,
                     const float* weight,
                     const float* bias,
                     float* y,
                     int count,
                     int channels,
                     int width) {
  launch_threads(static_cast<unsigned>(count) * channels,
                 causal_conv_add_kernel,
                 rows,
                 static_cast<std::size_t>(layer) * layout.layer_size + 2 * layout.kv_size,
                 x,
                 weight,
                 bias,
                 y,
                 count,
                 channels,
                 width);
}

void store_keys_values(const Row* rows,
                       CacheLayout layout,
                       int layer,
                       const float* qkv,
                       int count,
                       int n_heads,
                       int head_dim,
                       int capacity) {
  launch_threads(static_cast<unsigned>(count) * 2 * n_heads * head_dim,
                 store_keys_values_kernel,
                 rows,
                 static_cast<std::size_t>(layer) * layout.layer_size,
                 layout.kv_size,
                 qkv,
                 count,
                 n_heads,
                 head_dim,
                 capacity);
}

void attention(const Row* rows,
               CacheLayout layout,
               int layer,
               const float* queries,
               int query_stride,
               float* out,
               int count,
               int n_heads,
               int head_dim,
               int capacity,
               int window) {
  if (count == 0) {
    return;
  }
  const int columns = lane_columns(head_dim);
  const auto kernel = columns == 1   ? attention_kernel<1>
                      : columns == 2 ? attention_kernel<2>
                                     : attention_kernel<4>;
  launch(kernel,
         dim3(n_heads, count),
         dim3(SPLIT_WARPS * LANES),
         rows,
         static_cast<std::size_t>(layer) * layout.layer_size,
         layout.kv_size,
         queries,
         query_stride,
         out,
         n_heads,
         head_dim,
         capacity,
         window,
         1.f / sqrtf(static_cast<float>(head_dim)));
  CHECK(cudaGetLastError());
}

}
