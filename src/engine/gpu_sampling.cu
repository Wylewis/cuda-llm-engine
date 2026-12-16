#include "src/engine/gpu_sampling.h"

#include <math.h>

#include <cstddef>
#include <stdexcept>

#include "cuda_compat.h"

namespace engine::gpu {

namespace {

constexpr int SIZE = MAX_SAMPLING_VOCAB;  // potencia de 2: la pide el ordenamiento
constexpr int THREADS = BY_BACKEND(256, 16);

// Combina el valor de todos los hilos del bloque y se lo devuelve a todos.
// `scratch` es memoria compartida con un lugar por hilo.
template <class Combine>
__device__ float block_reduce(float* scratch, float value, Combine combine) {
  const int me = static_cast<int>(threadIdx.x);
  scratch[me] = value;
  __syncthreads();
  for (int width = THREADS / 2; width > 0; width /= 2) {
    if (me < width) {
      scratch[me] = combine(scratch[me], scratch[me + width]);
    }
    __syncthreads();
  }
  const float result = scratch[0];
  __syncthreads();
  return result;
}

struct Larger {
  __device__ float operator()(float a, float b) const {
    return a > b ? a : b;
  }
};

struct Smaller {
  __device__ float operator()(float a, float b) const {
    return a < b ? a : b;
  }
};

struct Plus {
  __device__ float operator()(float a, float b) const {
    return a + b;
  }
};

// Ordena de mas a menos probable, y entre iguales de menor a mayor indice, con
// una red bitonica: en cada pasada cada hilo compara los pares que le tocan y
// el bloque entero espera antes de la siguiente.
__device__ void sort_descending(float* weights, unsigned short* order) {
  for (int size = 2; size <= SIZE; size *= 2) {
    for (int stride = size / 2; stride > 0; stride /= 2) {
      for (int pair = static_cast<int>(threadIdx.x); pair < SIZE / 2; pair += THREADS) {
        const int low = pair / stride * (2 * stride) + pair % stride;
        // La primera pasada de cada tamano compara en espejo: asi todas las
        // comparaciones van en el mismo sentido.
        const int high =
            stride == size / 2 ? low / size * size + (size - 1 - low % size) : low + stride;
        const bool swap = weights[low] < weights[high] ||
                          (weights[low] == weights[high] && order[low] > order[high]);
        if (swap) {
          const float weight = weights[low];
          weights[low] = weights[high];
          weights[high] = weight;
          const unsigned short token = order[low];
          order[low] = order[high];
          order[high] = token;
        }
      }
      __syncthreads();
    }
  }
}

__global__ void sample_kernel(
    const float* logits, const SampleRow* rows, Token* tokens, int count, int vocab_size) {
  __shared__ float weights[SIZE];
  __shared__ unsigned short order[SIZE];
  __shared__ float scratch[THREADS];
  const int r = static_cast<int>(blockIdx.x);
  if (r >= count) {
    return;
  }
  const int me = static_cast<int>(threadIdx.x);
  const float* row = logits + static_cast<std::size_t>(r) * vocab_size;
  const Sampling sampling = rows[r].sampling;

  float highest = -INFINITY;
  for (int i = me; i < vocab_size; i += THREADS) {
    highest = fmaxf_(highest, row[i]);
  }
  highest = block_reduce(scratch, highest, Larger{});
  if (sampling.temperature == 0.f) {
    float first = static_cast<float>(SIZE);
    for (int i = me; i < vocab_size; i += THREADS) {
      if (row[i] == highest) {
        first = fminf_(first, static_cast<float>(i));
      }
    }
    first = block_reduce(scratch, first, Smaller{});
    if (me == 0) {
      tokens[r] = static_cast<Token>(first);
    }
    return;
  }

  float sum = 0.f;
  for (int i = me; i < SIZE; i += THREADS) {
    // Los lugares de sobra van al final del orden, con un peso imposible.
    const float weight = i < vocab_size ? expf((row[i] - highest) / sampling.temperature) : -1.f;
    weights[i] = weight;
    order[i] = static_cast<unsigned short>(i);
    sum += fmaxf_(weight, 0.f);
  }
  float total = block_reduce(scratch, sum, Plus{});
  sort_descending(weights, order);

  const int limit = sampling.top_k > 0 && sampling.top_k < vocab_size ? sampling.top_k : vocab_size;
  if (limit < vocab_size) {
    sum = 0.f;
    for (int i = me; i < limit; i += THREADS) {
      sum += weights[i];
    }
    total = block_reduce(scratch, sum, Plus{});
  }
  // El corte y la eleccion recorren los mas probables en orden: los hace un
  // solo hilo, que suele mirar pocos.
  if (me == 0) {
    float mass = 0.f;
    int kept = 0;
    while (kept < limit && (kept == 0 || mass < sampling.top_p * total)) {
      mass += weights[kept];
      ++kept;
    }
    const float target = rows[r].u * mass;
    float reached = 0.f;
    int chosen = 0;
    for (; chosen < kept - 1; ++chosen) {
      reached += weights[chosen];
      if (reached > target) {
        break;
      }
    }
    tokens[r] = static_cast<Token>(order[chosen]);
  }
}

}

void sample(const float* logits, const SampleRow* rows, Token* tokens, int count, int vocab_size) {
  if (vocab_size > MAX_SAMPLING_VOCAB) {
    throw std::invalid_argument("el sampling en GPU admite hasta 1024 tokens de vocabulario");
  }
  if (count == 0) {
    return;
  }
  launch(sample_kernel, dim3(count), dim3(THREADS), logits, rows, tokens, count, vocab_size);
  CHECK(cudaGetLastError());
}

}
