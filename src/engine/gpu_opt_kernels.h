#pragma once

// Versiones optimizadas de los kernels de gpu_kernels.h. Reciben lo mismo y
// dan el mismo resultado salvo redondeo: suman en otro orden. Quedan todos los
// pasos de cada optimizacion, no solo el ultimo, porque se miden uno por uno.

namespace engine::gpu::opt {

// Que hace un kernel con cada salida que calcula. Las dos ultimas ahorran un
// kernel aparte que volveria a leer y escribir lo mismo.
enum class Finish {
  Write,  // y = salida
  Gelu,   // y = gelu(salida)
  Add,    // y += salida
};

// Paso 1: un warp por salida. Los 32 hilos leen 32 valores seguidos de la fila
// de pesos y 32 de la de entrada, cada uno suma los suyos y al final juntan
// las sumas. Cada salida tarda in / 32 productos en serie y no `in`.
void linear_warp(const float* x,
                 const float* weight,
                 const float* bias,
                 float* y,
                 int rows,
                 int in,
                 int out,
                 Finish finish = Finish::Write);

// Paso 2: un bloque por cuadrado de 16 filas por 16 salidas. El bloque copia a
// la memoria compartida un tramo de sus 16 filas de entrada y de sus 16 filas
// de pesos, y cada valor leido se usa 16 veces.
void linear_tiled(const float* x,
                  const float* weight,
                  const float* bias,
                  float* y,
                  int rows,
                  int in,
                  int out,
                  Finish finish = Finish::Write);

// Paso 3: lo mismo con 4 x 4 salidas por hilo, acumuladas en registros. El
// bloque cubre 64 filas por 64 salidas, cada valor leido de la memoria global
// se usa 64 veces y cada lectura de la compartida, 4.
void linear_registers(const float* x,
                      const float* weight,
                      const float* bias,
                      float* y,
                      int rows,
                      int in,
                      int out,
                      Finish finish = Finish::Write);

// linear_warp o linear_registers, la mas rapida segun cuantas salidas hay que
// calcular, por lo medido en la entrada 14 de docs/bitacora.md.
void linear(const float* x,
            const float* weight,
            const float* bias,
            float* y,
            int rows,
            int in,
            int out,
            Finish finish = Finish::Write);

// Un warp por fila: cada hilo suma sus valores y el warp junta las sumas. La
// fila se recorre tres veces, como en la primera version, en width / 32 pasos.
void layer_norm(
    const float* x, const float* weight, const float* bias, float* y, int rows, int width);

// La convolucion de la primera version, sumada a lo que ya hay en `y`.
void causal_conv_add(const float* x,
                     const float* history,
                     const float* weight,
                     const float* bias,
                     float* y,
                     int rows,
                     int channels,
                     int width);

// La atencion en un solo kernel, sin la matriz de puntajes. El softmax se hace
// sobre la marcha: se lleva el mayor puntaje visto, la suma de las partes y la
// salida; si aparece uno mayor, lo acumulado se reescala. Reciben lo mismo que
// gpu::attention, sin `scores`.

// Un warp por consulta y cabeza. Los 8 warps de un bloque son consultas
// seguidas de una misma cabeza y recorren a la par las mismas claves.
void attention_fused(const float* queries,
                     int query_stride,
                     const float* keys,
                     const float* values,
                     float* out,
                     int rows,
                     int first_pos,
                     int n_heads,
                     int head_dim,
                     int capacity,
                     int window);

// Un bloque por consulta y cabeza: sus warps se reparten las claves y al final
// juntan sus resultados. Para cuando hay pocas consultas, como en el decode.
void attention_split(const float* queries,
                     int query_stride,
                     const float* keys,
                     const float* values,
                     float* out,
                     int rows,
                     int first_pos,
                     int n_heads,
                     int head_dim,
                     int capacity,
                     int window);

// La mas rapida de las dos segun cuantos pares de consulta y cabeza hay.
void attention(const float* queries,
               int query_stride,
               const float* keys,
               const float* values,
               float* out,
               int rows,
               int first_pos,
               int n_heads,
               int head_dim,
               int capacity,
               int window);

}
