cmake_minimum_required(VERSION 3.18)
project(cuda_llm_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(USE_CUDA "Compilar los .cu con nvcc para una GPU NVIDIA; apagado, los mismos .cu se compilan como C++ sobre la emulacion de cuda_compat.h" OFF)
option(ENABLE_TSAN "Instrumentar con ThreadSanitizer (solo sin USE_CUDA)" OFF)
option(ENABLE_ASAN "Instrumentar con AddressSanitizer (solo sin USE_CUDA)" OFF)

if(ENABLE_TSAN AND ENABLE_ASAN)
  message(FATAL_ERROR "ENABLE_TSAN y ENABLE_ASAN no pueden combinarse: los dos sanitizers son incompatibles entre si")
endif()
if(USE_CUDA AND (ENABLE_TSAN OR ENABLE_ASAN))
  message(FATAL_ERROR "Los sanitizers instrumentan la emulacion en CPU: configure sin USE_CUDA")
endif()

find_package(Threads REQUIRED)

if(USE_CUDA)
  # "native" compila para la GPU de esta maquina; CMake lo entiende desde la 3.24.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT CMAKE_VERSION VERSION_LESS 3.24)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  find_package(CUDAToolkit REQUIRED)
  message(STATUS "USE_CUDA: los .cu se compilan con nvcc ${CMAKE_CUDA_COMPILER_VERSION}")
else()
  message(STATUS "USE_CUDA apagado: los .cu se compilan como C++ sobre la emulacion de cuda_compat.h")
endif()

# Declara fuentes .cu. Con USE_CUDA las compila nvcc; sin ella son C++17 normal
# sobre la emulacion del curso, asi todo se construye y se prueba sin GPU.
function(mark_gpu_sources)
  if(NOT USE_CUDA)
    set_source_files_properties(${ARGN} PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-x;c++")
  endif()
endfunction()

# Opciones comunes a todo target del proyecto. cuda_compat.h entra como SYSTEM
# para que una cabecera de terceros no genere warnings bajo -Wall -Wextra.
function(configure_engine_target target)
  target_include_directories(${target} SYSTEM PRIVATE ${CMAKE_SOURCE_DIR}/third_party/cuda_compat)
  target_include_directories(${target} PRIVATE ${CMAKE_SOURCE_DIR})
  # -ffp-contract=off: cada multiplicacion y cada suma redondean por separado,
  # como estan escritas. Si no, el compilador las funde en una sola instruccion
  # en unos lazos y en otros no, y dos formas de la misma cuenta dejan de dar el
  # mismo resultado bit a bit segun el compilador y el procesador.
  # -falign-loops=64: cada lazo empieza en un multiplo de 64 bytes. Si no, donde
  # queda un lazo depende de cuanto codigo se enlazo antes, y el mismo kernel
  # midio entre 21 y 57 % mas lento en un ejecutable que en otro
  # (docs/bitacora.md, entrada 9).
  target_compile_options(${target} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall>
    $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
    $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>
    $<$<COMPILE_LANGUAGE:CXX>:-falign-loops=64>)
  target_link_libraries(${target} PRIVATE Threads::Threads)
  if(USE_CUDA)
    # NVTX son solo cabeceras, que buscan al perfilador con dlopen.
    target_compile_definitions(${target} PRIVATE WITH_NVTX)
    target_link_libraries(${target} PRIVATE CUDA::cudart ${CMAKE_DL_LIBS})
  endif()
  if(ENABLE_TSAN)
    target_compile_options(${target} PRIVATE -fsanitize=thread -g)
    target_link_libraries(${target} PRIVATE -fsanitize=thread)
  elseif(ENABLE_ASAN)
    target_compile_options(${target} PRIVATE -fsanitize=address -fno-omit-frame-pointer -g)
    target_link_libraries(${target} PRIVATE -fsanitize=address)
  endif()
endfunction()

enable_testing()

# Una prueba es un ejecutable que imprime PASS o FAIL y sale con un codigo
# distinto de cero si algo falla; ctest las corre todas.
function(add_engine_test name)
  add_executable(${name} ${ARGN})
  target_include_directories(${name} PRIVATE ${CMAKE_SOURCE_DIR}/tests)
  # Para las pruebas que leen archivos del repositorio, como el modelo entrenado.
  target_compile_definitions(${name} PRIVATE REPO_ROOT="${CMAKE_SOURCE_DIR}")
  configure_engine_target(${name})
  add_test(NAME ${name} COMMAND ${name})
endfunction()

# Un benchmark mide y no decide PASS o FAIL. ctest lo corre con --quick solo
# para comprobar que sigue compilando y terminando bien; los tiempos se toman
# corriendo el ejecutable a mano.
function(add_engine_bench name)
  add_executable(${name} ${ARGN})
  target_compile_definitions(${name} PRIVATE BENCH_BUILD_TYPE="${CMAKE_BUILD_TYPE}")
  configure_engine_target(${name})
  add_test(NAME ${name}_quick COMMAND ${name} --quick)
endfunction()

mark_gpu_sources(
  src/tokenizer/gpu_bpe.cu
  src/engine/gpu_engine.cu
  src/engine/gpu_kernels.cu
  src/engine/gpu_opt_kernels.cu
  src/engine/gpu_sampling.cu
  src/engine/gpu_batch_kernels.cu
  tests/toolchain_test.cu
  tests/gpu_buffer_test.cu
  tests/gpu_kernels_test.cu
  tests/gpu_opt_kernels_test.cu
  tests/gpu_sampling_test.cu
  tests/gpu_engine_test.cu
  tests/gpu_reference_test.cu
  tests/gpu_bpe_test.cu
  bench/launch_overhead_bench.cu
  bench/gpu_kernels_bench.cu
  bench/gpu_linear_bench.cu
  bench/gpu_attention_bench.cu
  bench/gpu_sampling_bench.cu
  bench/gpu_prefill_bench.cu
  bench/gpu_decode_bench.cu
  bench/gpu_batch_bench.cu
  bench/server_bench.cu
  bench/scale_bench.cu
  bench/scoreboard_bench.cu
  bench/timeline_bench.cu
  bench/roofline_bench.cu
  bench/gpu_crossover_bench.cu
  bench/gpu_bpe_bench.cu)


add_library(engine STATIC
  src/engine/weights.cpp
  src/engine/cpu_kernels.cpp
  src/engine/cpu_mt_kernels.cpp
  src/engine/cpu_engine.cpp
  src/engine/sampling.cpp
  src/engine/sequence.cpp
  src/engine/thread_pool.cpp)
configure_engine_target(engine)

add_library(tokenizer STATIC
  src/tokenizer/bpe.cpp
  src/tokenizer/bpe_threads.cpp)
configure_engine_target(tokenizer)
# Solo por su pool de hilos.
target_link_libraries(tokenizer PUBLIC engine)

add_library(tokenizer_gpu STATIC src/tokenizer/gpu_bpe.cu)
configure_engine_target(tokenizer_gpu)
target_link_libraries(tokenizer_gpu PUBLIC tokenizer)

# El motor de GPU y sus kernels. Sin USE_CUDA son los mismos .cu sobre la
# emulacion, y se construyen y se prueban igual.
add_library(engine_gpu STATIC
  src/engine/gpu_kernels.cu
  src/engine/gpu_opt_kernels.cu
  src/engine/gpu_sampling.cu
  src/engine/gpu_batch_kernels.cu
  src/engine/gpu_engine.cu)
configure_engine_target(engine_gpu)
target_link_libraries(engine_gpu PUBLIC engine)

add_library(server STATIC
  src/server/cpu_backend.cpp
  src/server/gpu_backend.cpp
  src/server/metrics_printer.cpp
  src/server/server.cpp)
configure_engine_target(server)
target_link_libraries(server PUBLIC engine_gpu tokenizer)

add_engine_test(toolchain_test tests/toolchain_test.cu)
add_engine_test(gpu_buffer_test tests/gpu_buffer_test.cu)
foreach(name
    gpu_kernels_test
    gpu_opt_kernels_test
    gpu_sampling_test
    gpu_engine_test
    gpu_reference_test)
  add_engine_test(${name} tests/${name}.cu)
  target_link_libraries(${name} PRIVATE engine_gpu)
endforeach()
add_engine_test(gpu_bpe_test tests/gpu_bpe_test.cu)
target_link_libraries(gpu_bpe_test PRIVATE tokenizer_gpu)
add_engine_test(bench_harness_test tests/bench_harness_test.cpp)
foreach(name
    bpe_test
    bpe_threads_test)
  add_engine_test(${name} tests/${name}.cpp)
  target_link_libraries(${name} PRIVATE tokenizer)
endforeach()
foreach(name
    weights_test
    thread_pool_test
    cpu_kernels_test
    cpu_mt_kernels_test
    cpu_engine_test
    sampling_test
    reference_test)
  add_engine_test(${name} tests/${name}.cpp)
  target_link_libraries(${name} PRIVATE engine)
endforeach()

foreach(name
    server_test
    gpu_server_test)
  add_engine_test(${name} tests/${name}.cpp)
  target_link_libraries(${name} PRIVATE server)
endforeach()

add_executable(bpe tools/bpe.cpp)
configure_engine_target(bpe)
target_link_libraries(bpe PRIVATE tokenizer_gpu)
add_test(NAME bpe_cli_test COMMAND sh ${CMAKE_SOURCE_DIR}/tests/bpe_cli_test.sh $<TARGET_FILE:bpe>)

add_executable(generate tools/generate.cpp)
configure_engine_target(generate)
target_link_libraries(generate PRIVATE engine_gpu tokenizer)
add_test(NAME generate_cli_test
  COMMAND sh ${CMAKE_SOURCE_DIR}/tests/generate_cli_test.sh
    $<TARGET_FILE:generate> ${CMAKE_SOURCE_DIR}/models/tinystories)

add_executable(serve tools/serve.cpp)
configure_engine_target(serve)
target_link_libraries(serve PRIVATE server)
add_test(NAME serve_cli_test
  COMMAND sh ${CMAKE_SOURCE_DIR}/tests/serve_cli_test.sh
    $<TARGET_FILE:serve> $<TARGET_FILE:generate> ${CMAKE_SOURCE_DIR}/models/tinystories)

add_engine_bench(launch_overhead_bench bench/launch_overhead_bench.cu)
foreach(name
    gpu_kernels_bench
    gpu_linear_bench
    gpu_attention_bench
    gpu_sampling_bench
    gpu_prefill_bench
    gpu_decode_bench
    gpu_batch_bench
    roofline_bench
    gpu_crossover_bench
    scale_bench)
  add_engine_bench(${name} bench/${name}.cu)
  target_link_libraries(${name} PRIVATE engine_gpu)
endforeach()
add_engine_bench(server_overhead_bench bench/server_overhead_bench.cpp)
target_link_libraries(server_overhead_bench PRIVATE server)
add_engine_bench(server_bench bench/server_bench.cu)
target_link_libraries(server_bench PRIVATE server)
add_engine_bench(scoreboard_bench bench/scoreboard_bench.cu)
target_link_libraries(scoreboard_bench PRIVATE server tokenizer_gpu)
add_engine_bench(timeline_bench bench/timeline_bench.cu)
target_link_libraries(timeline_bench PRIVATE server)
add_engine_bench(bpe_train_bench bench/bpe_train_bench.cpp)
target_link_libraries(bpe_train_bench PRIVATE tokenizer)
add_engine_bench(bpe_encode_bench bench/bpe_encode_bench.cpp)
target_link_libraries(bpe_encode_bench PRIVATE tokenizer)
add_engine_bench(bpe_threads_bench bench/bpe_threads_bench.cpp)
target_link_libraries(bpe_threads_bench PRIVATE tokenizer)
add_engine_bench(gpu_bpe_bench bench/gpu_bpe_bench.cu)
target_link_libraries(gpu_bpe_bench PRIVATE tokenizer_gpu)
foreach(name
    prefill_bench
    decode_bench
    kernels_bench
    decode_layers_bench
    linear_bench
    pool_bench
    kernels_threads_bench
    engine_threads_bench)
  add_engine_bench(${name} bench/${name}.cpp)
  target_link_libraries(${name} PRIVATE engine)
endforeach()

# Las pruebas en Python corren con el python3 que este en el PATH. Si no hay
# ninguno, no se registran y el resto se construye igual.
find_program(PYTHON3_EXECUTABLE python3)
if(PYTHON3_EXECUTABLE)
  foreach(name
      model_files_test
      notebook_test
      nsys_summary_test
      plot_losses_test
      plot_test
      report_test
      roofline_test
      show_reference_test
      split_tokens_test
      third_party_test
      training_summary_test
      weights_to_torch_test)
    add_test(NAME ${name} COMMAND ${PYTHON3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/${name}.py)
  endforeach()
endif()
