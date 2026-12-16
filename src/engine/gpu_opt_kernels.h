#pragma once

// Versiones optimizadas de los kernels de gpu_kernels.h. Reciben lo mismo y
// dan el mismo resultado salvo redondeo: suman en otro orden. Quedan todos los
// pasos de cada optimizacion, no solo el ultimo, porque se miden uno por uno.

namespace engine::gpu::opt {

// Paso 1: un warp por salida. Los 32 hilos leen 32 valores seguidos de la fila
// de pesos y 32 de la de entrada, cada uno suma los suyos y al final juntan
// las sumas. Cada salida tarda in / 32 productos en serie y no `in`.
void linear_warp(
    const float* x, const float* weight, const float* bias, float* y, int rows, int in, int out);

// Paso 2: un bloque por cuadrado de 16 filas por 16 salidas. El bloque copia a
// la memoria compartida un tramo de sus 16 filas de entrada y de sus 16 filas
// de pesos, y cada valor leido se usa 16 veces.
void linear_tiled(
    const float* x, const float* weight, const float* bias, float* y, int rows, int in, int out);

// Paso 3: lo mismo con 4 x 4 salidas por hilo, acumuladas en registros. El
// bloque cubre 64 filas por 64 salidas, cada valor leido de la memoria global
// se usa 64 veces y cada lectura de la compartida, 4.
void linear_registers(
    const float* x, const float* weight, const float* bias, float* y, int rows, int in, int out);

// linear_warp o linear_registers, la mas rapida segun cuantas salidas hay que
// calcular, por lo medido en la entrada 14 de docs/bitacora.md.
void linear(
    const float* x, const float* weight, const float* bias, float* y, int rows, int in, int out);

}
