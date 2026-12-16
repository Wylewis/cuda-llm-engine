#pragma once

// Las versiones del motor de GPU que se miden lado a lado: la primera y cada
// optimizacion agregada a las anteriores.

#include <string>
#include <vector>

#include "src/engine/gpu_engine.h"

namespace bench {

struct GpuVersion {
  std::string variant;
  engine::GpuKernels kernels;
};

// Con `quick`, solo la primera y la ultima.
inline std::vector<GpuVersion> gpu_versions(bool quick) {
  if (quick) {
    return {{"gpu_naive", engine::GpuKernels::naive()}, {"gpu_opt", {}}};
  }
  //                       lineal LayerNorm atencion fusionado
  return {{"gpu_naive", {false, false, false, false}},
          {"gpu_linear", {true, false, false, false}},
          {"gpu_layer_norm", {true, true, false, false}},
          {"gpu_attention", {true, true, true, false}},
          {"gpu_opt", {true, true, true, true}}};
}

}
