#pragma once

// Un arreglo en la memoria de la GPU. Lo pide al construirse y lo libera al
// destruirse; se puede mover, no copiar. Usa CUDA: solo lo incluyen los .cu.

#include <cstddef>
#include <utility>

#include "cuda_compat.h"

namespace engine::gpu {

template <class T>
class Buffer {
 public:
  Buffer() = default;

  // Lugar para `count` valores, sin inicializar.
  explicit Buffer(std::size_t count) : count_(count) {
    if (count_ > 0) {
      CHECK(cudaMalloc(&data_, count_ * sizeof(T)));
    }
  }

  // Una copia en la GPU de `count` valores del host.
  Buffer(const T* host, std::size_t count) : Buffer(count) {
    upload(host, count);
  }

  Buffer(Buffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)), count_(std::exchange(other.count_, 0)) {
  }

  Buffer& operator=(Buffer&& other) noexcept {
    if (this != &other) {
      release();
      data_ = std::exchange(other.data_, nullptr);
      count_ = std::exchange(other.count_, 0);
    }
    return *this;
  }

  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;

  ~Buffer() {
    release();
  }

  // El puntero en la GPU, para pasarlo a un kernel. Nulo si esta vacio.
  T* data() const {
    return data_;
  }

  std::size_t size() const {
    return count_;
  }

  // Copia `count` valores del host al principio del arreglo; `count` no puede
  // pasar de size(). Como toda copia de CUDA, espera a los kernels pendientes.
  void upload(const T* host, std::size_t count) {
    if (count > 0) {
      CHECK(cudaMemcpy(data_, host, count * sizeof(T), cudaMemcpyHostToDevice));
    }
  }

  // Copia los primeros `count` valores al host.
  void download(T* host, std::size_t count) const {
    if (count > 0) {
      CHECK(cudaMemcpy(host, data_, count * sizeof(T), cudaMemcpyDeviceToHost));
    }
  }

 private:
  void release() {
    if (data_ != nullptr) {
      CHECK(cudaFree(data_));
    }
    data_ = nullptr;
    count_ = 0;
  }

  T* data_ = nullptr;
  std::size_t count_ = 0;
};

}
