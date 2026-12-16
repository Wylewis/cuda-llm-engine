#pragma once

// Un kernel que calcula mal tambien puede ser rapido: los benchmarks de GPU
// comprueban su salida contra la de CPU en la misma corrida en que la miden.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace bench {

// Compara `count` valores que bajaron de la GPU con los de CPU. Los da por
// buenos si distan menos que RELATIVE_TOLERANCE del mayor valor de la salida,
// o si son identicos cuando la operacion solo suma. Las cotas por operacion
// estan en tests/gpu_kernels_test.cu; aqui solo se descarta, en la misma
// corrida en que se mide, un kernel que calcule mal.
inline constexpr double RELATIVE_TOLERANCE = 1e-5;

struct Accuracy {
  double error = 0.0;
  double largest = 0.0;
};

inline void check(const std::string& what,
                  const float* actual,
                  const float* expected,
                  std::size_t count,
                  bool exact,
                  Accuracy& worst) {
  double error = 0.0;
  double largest = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    error = std::max(error,
                     std::fabs(static_cast<double>(actual[i]) - static_cast<double>(expected[i])));
    largest = std::max(largest, std::fabs(static_cast<double>(expected[i])));
  }
  const double tolerance = exact ? 0.0 : RELATIVE_TOLERANCE * std::max(1.0, largest);
  // Negado a proposito: un NaN tampoco pasa.
  if (!(error <= tolerance)) {
    std::fprintf(stderr,
                 "%s: la GPU difiere de la CPU en %g y la tolerancia es %g\n",
                 what.c_str(),
                 error,
                 tolerance);
    std::exit(1);
  }
  worst.error = std::max(worst.error, error);
  worst.largest = std::max(worst.largest, largest);
}

}
