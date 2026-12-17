#pragma once

// Un rango con nombre en la linea de tiempo de Nsight Systems, desde que se crea
// hasta que termina su bloque. Con nvcc usa NVTX, que sin un perfilador delante
// cuesta unos nanosegundos; en la emulacion no hace nada.
//
// El rango mide el hilo de CPU que lo abre. Los kernels que se lanzan dentro
// pueden correr despues de que se cierre: nsys sabe cual lanzo cada uno.

#ifdef WITH_NVTX
#include <nvtx3/nvToolsExt.h>
#endif

namespace engine {

class Range {
 public:
#ifdef WITH_NVTX
  explicit Range(const char* name) {
    nvtxRangePushA(name);
  }

  ~Range() {
    nvtxRangePop();
  }
#else
  explicit Range(const char*) {
  }

  // Declarado aunque no haga nada: si no, -Wall avisa que nadie usa el rango.
  ~Range() {
  }
#endif

  Range(const Range&) = delete;
  Range& operator=(const Range&) = delete;
};

}
