#include "src/engine/gpu_opt_kernels.h"

#include <cstddef>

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

__device__ float warp_sum(float value) {
  for (int offset = LANES / 2; offset > 0; offset /= 2) {
    value += __shfl_down_sync(0xffffffffu, value, offset);
  }
  return value;  // solo el hilo 0 del warp tiene la suma completa
}

__global__ void linear_warp_kernel(
    const float* x, const float* weight, const float* bias, float* y, int rows, int in, int out) {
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
    y[index] = bias != nullptr ? sum + bias[o] : sum;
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
__global__ void linear_tile_kernel(
    const float* x, const float* weight, const float* bias, float* y, int rows, int in, int out) {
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
        y[static_cast<std::size_t>(r) * out + o] =
            bias != nullptr ? sums[a][b] + bias[o] : sums[a][b];
      }
    }
  }
}

template <int Registers>
void launch_tiles(
    const float* x, const float* weight, const float* bias, float* y, int rows, int in, int out) {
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
         out);
  CHECK(cudaGetLastError());
}

}

void linear_warp(
    const float* x, const float* weight, const float* bias, float* y, int rows, int in, int out) {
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
         out);
  CHECK(cudaGetLastError());
}

void linear_tiled(
    const float* x, const float* weight, const float* bias, float* y, int rows, int in, int out) {
  launch_tiles<1>(x, weight, bias, y, rows, in, out);
}

void linear_registers(
    const float* x, const float* weight, const float* bias, float* y, int rows, int in, int out) {
  launch_tiles<REGISTERS>(x, weight, bias, y, rows, in, out);
}

void linear(
    const float* x, const float* weight, const float* bias, float* y, int rows, int in, int out) {
  // Con pocas salidas los cuadrados de 64 x 64 no alcanzan a ocupar la tarjeta
  // y manda lo que tarda cada hilo en recorrer las entradas. El limite es el
  // cruce medido en la entrada 14 de la bitacora, con capas de 256 a 4096
  // salidas. En la emulacion el kernel por warps es lo mas lento: ahi se usa
  // solo con una fila.
  constexpr long FEW_OUTPUTS = BY_BACKEND(55000, 0);
  if (rows == 1 || static_cast<long>(rows) * out < FEW_OUTPUTS) {
    linear_warp(x, weight, bias, y, rows, in, out);
  } else {
    linear_registers(x, weight, bias, y, rows, in, out);
  }
}

}
