#pragma once

// Piezas de los kernels optimizados que comparten varios .cu. Solo las incluyen
// los .cu del motor.

#include <math.h>

#include <stdexcept>

#include "cuda_compat.h"

namespace engine::gpu {

// Hilos por warp. Para nvcc, warpSize es una variable y no una constante.
constexpr int LANES = 32;

// La suma de los 32 hilos, en todos ellos.
__device__ inline float warp_sum_everywhere(float value) {
  for (int mask = 1; mask < LANES; mask *= 2) {
    value += __shfl_xor_sync(0xffffffffu, value, mask);
  }
  return value;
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

__device__ inline int first_attended(int pos, int window) {
  return window > 0 ? imax(0, pos - window + 1) : 0;
}

// Cuantas columnas de la cabeza le tocan a cada hilo de un warp: 1, 2 o 4, las
// versiones que hay de cada kernel. Los modelos del enunciado usan 2.
inline int lane_columns(int head_dim) {
  const int limit = imin(4, SPLIT_WARPS);
  for (int columns = 1; columns <= limit; columns *= 2) {
    if (head_dim <= columns * LANES) {
      return columns;
    }
  }
  throw std::invalid_argument("la atencion optimizada no admite cabezas tan anchas");
}

// Lo que cada warp de un bloque acumulo con su parte de las claves, en memoria
// compartida.
template <int Columns>
struct SplitAttention {
  float highest[SPLIT_WARPS];
  float total[SPLIT_WARPS];
  float mixed[SPLIT_WARPS][Columns * LANES];
};

// Junta lo de todos los warps del bloque y deja la salida de la cabeza en
// `out`. La llaman todos los hilos, cada uno con lo que acumulo su warp.
template <int Columns>
__device__ void merge_split(SplitAttention<Columns>& shared,
                            const RunningAttention<Columns>& running,
                            float* out,
                            int head_dim) {
  const int warp = static_cast<int>(threadIdx.x) / LANES;
  const int lane = static_cast<int>(threadIdx.x) % LANES;
  if (lane == 0) {
    shared.highest[warp] = running.highest;
    shared.total[warp] = running.total;
  }
  for (int i = 0; i < Columns; ++i) {
    shared.mixed[warp][lane + i * LANES] = running.mixed[i];
  }
  __syncthreads();

  // Cada hilo escribe una columna de la salida. Un warp que no atendio ninguna
  // clave tiene -infinito y no pesa nada.
  const int j = static_cast<int>(threadIdx.x);
  if (j >= head_dim) {
    return;
  }
  float top = shared.highest[0];
  for (int w = 1; w < SPLIT_WARPS; ++w) {
    top = fmaxf_(top, shared.highest[w]);
  }
  float all = 0.f;
  float mixed = 0.f;
  for (int w = 0; w < SPLIT_WARPS; ++w) {
    const float factor = expf(shared.highest[w] - top);
    all += factor * shared.total[w];
    mixed += factor * shared.mixed[w][j];
  }
  out[j] = mixed / all;
}

}
