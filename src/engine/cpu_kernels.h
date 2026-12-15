#pragma once

// Las operaciones del modelo en un hilo de CPU, escritas de la forma mas
// directa. Son la referencia del motor: cada version con hilos y cada kernel de
// GPU se compara contra estas, y estas contra PyTorch.
//
// Las matrices van por filas, una fila por posicion de la secuencia. Salvo que
// se diga otra cosa, la salida no puede solaparse con las entradas.

#include <cstddef>
#include <cstdint>

namespace engine::cpu {

// x[r] = tok_emb[tokens[r]] + pos_emb[first_pos + r].
void embed(const std::uint16_t* tokens,
           int first_pos,
           const float* tok_emb,
           const float* pos_emb,
           float* x,
           int rows,
           int width);

// Normaliza cada fila con su media y su varianza y aplica weight y bias. La
// varianza es la sesgada y eps = 1e-5, como nn.LayerNorm en la referencia.
void layer_norm(
    const float* x, const float* weight, const float* bias, float* y, int rows, int width);

// y[r] = x[r] W^T + bias, con weight de [out x in] como nn.Linear. Sin bias si
// `bias` es nulo: asi se calculan los logits contra la tabla de embeddings.
void linear(
    const float* x, const float* weight, const float* bias, float* y, int rows, int in, int out);

// Tres formas mas rapidas de hacer lo mismo que `linear`. Quedan las tres
// porque son los pasos de una optimizacion que se mide uno por uno, en
// bench/linear_bench.cpp. El motor usa la ultima.

// El producto escalar de cada salida, repartido en 8 acumuladores para que una
// suma no tenga que esperar a la anterior. Suma en otro orden que `linear`, asi
// que el resultado difiere en los ultimos digitos.
void linear_unrolled(
    const float* x, const float* weight, const float* bias, float* y, int rows, int in, int out);

// Deja en `transposed`, de [cols x rows], la traspuesta de `matrix`, de [rows x cols].
void transpose(const float* matrix, float* transposed, int rows, int cols);

// Toma una entrada por vez y la suma, multiplicada por su columna de pesos, a
// todas las salidas. `weight_t` es la traspuesta de la matriz de `linear`, de
// [in x out]. Cada salida recibe las mismas sumas y en el mismo orden que en
// `linear`: el resultado es identico.
void linear_axpy(
    const float* x, const float* weight_t, const float* bias, float* y, int rows, int in, int out);

// Lo mismo de a 4 filas por pasada sobre los pesos, para que cada peso que se
// lee se use 4 veces. Tambien da el resultado identico al de `linear`.
void linear_axpy_blocked(
    const float* x, const float* weight_t, const float* bias, float* y, int rows, int in, int out);

// Las salidas out_begin .. out_end - 1 de linear_axpy_blocked, y nada mas: el
// resto de `y` queda como estaba. Varios hilos pueden repartirse asi las
// salidas de una misma capa, y cada uno recorre solo su franja de la matriz.
void linear_axpy_blocked_slice(const float* x,
                               const float* weight_t,
                               const float* bias,
                               float* y,
                               int rows,
                               int in,
                               int out,
                               int out_begin,
                               int out_end);

// GELU exacta, 0.5 x (1 + erf(x / sqrt(2))), en el lugar.
void gelu(float* x, std::size_t count);

// y += x.
void add(float* y, const float* x, std::size_t count);

// Convolucion causal con un filtro por canal:
//   y[t][c] = bias[c] + suma_j weight[c][j] * x[t - (width - 1) + j][c]
// `history` son las width - 1 filas que vienen justo antes de x[0], la mas
// vieja primero; al principio de la secuencia son ceros.
void causal_conv(const float* x,
                 const float* history,
                 const float* weight,
                 const float* bias,
                 float* y,
                 int rows,
                 int channels,
                 int width);

// Deja en `history` las width - 1 filas que quedan justo antes de la proxima
// fila: las ultimas de lo que habia en `history` seguido de las de `x`.
void shift_history(float* history, const float* x, int rows, int channels, int width);

// Guarda las claves y los valores de `rows` posiciones desde `first_pos`. Los
// toma de qkv, de [rows x 3 d_model] con las columnas de q, las de k y las de
// v. `keys` y `values` van por cabeza: [n_heads][capacity][head_dim].
void store_keys_values(const float* qkv,
                       float* keys,
                       float* values,
                       int rows,
                       int first_pos,
                       int n_heads,
                       int head_dim,
                       int capacity);

// Atencion causal. La consulta i esta en la posicion p = first_pos + i y
// atiende a las claves 0 .. p; con window > 0, solo a las ultimas `window`.
// Las consultas son las primeras n_heads * head_dim columnas de cada fila de
// `queries`, cuyas filas miden `query_stride`. `out` es [rows x n_heads * head_dim].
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

// Lo mismo que `attention`, pero solo para algunos pares de fila y cabeza. Los
// pares se numeran fila * n_heads + cabeza, y se calculan `first`, first + step,
// first + 2 step... El resto de `out` queda como estaba. Varios hilos se
// reparten asi los pares intercalados, porque las ultimas filas atienden a mas
// claves que las primeras y dar a cada hilo un tramo seguido los cargaria
// distinto.
void attention_pairs(const float* queries,
                     int query_stride,
                     const float* keys,
                     const float* values,
                     float* out,
                     int rows,
                     int first_pos,
                     int n_heads,
                     int head_dim,
                     int capacity,
                     int window,
                     int first,
                     int step);

// El indice del mayor valor; en un empate, el primero.
int argmax(const float* values, int count);

}
