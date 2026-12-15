#include "src/engine/cpu_mt_kernels.h"

#include "src/engine/cpu_kernels.h"

namespace engine::cpu_mt {

void linear_by_rows(ThreadPool& pool,
                    const float* x,
                    const float* weight_t,
                    const float* bias,
                    float* y,
                    int rows,
                    int in,
                    int out,
                    int grain) {
  pool.parallel_for(rows, grain, [&](int begin, int end) {
    cpu::linear_axpy_blocked(x + static_cast<std::size_t>(begin) * in,
                             weight_t,
                             bias,
                             y + static_cast<std::size_t>(begin) * out,
                             end - begin,
                             in,
                             out);
  });
}

void linear_by_outputs(ThreadPool& pool,
                       const float* x,
                       const float* weight_t,
                       const float* bias,
                       float* y,
                       int rows,
                       int in,
                       int out,
                       int grain) {
  pool.parallel_for(out, grain, [&](int begin, int end) {
    cpu::linear_axpy_blocked_slice(x, weight_t, bias, y, rows, in, out, begin, end);
  });
}

void attention(ThreadPool& pool,
               const float* queries,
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
               int grain) {
  // Se reparten los numeros de parte, no los pares: la parte p se queda con
  // los pares p, p + parts, p + 2 parts...
  const int parts = pool.parts(rows * n_heads, grain);
  pool.parallel_for(parts, 1, [&](int begin, int end) {
    for (int part = begin; part < end; ++part) {
      cpu::attention_pairs(queries,
                           query_stride,
                           keys,
                           values,
                           out,
                           rows,
                           first_pos,
                           n_heads,
                           head_dim,
                           capacity,
                           window,
                           part,
                           parts);
    }
  });
}

void gelu(ThreadPool& pool, float* x, std::size_t count, int grain) {
  pool.parallel_for(static_cast<int>(count), grain, [&](int begin, int end) {
    cpu::gelu(x + begin, static_cast<std::size_t>(end - begin));
  });
}

void layer_norm(ThreadPool& pool,
                const float* x,
                const float* weight,
                const float* bias,
                float* y,
                int rows,
                int width,
                int grain) {
  pool.parallel_for(rows, grain, [&](int begin, int end) {
    cpu::layer_norm(x + static_cast<std::size_t>(begin) * width,
                    weight,
                    bias,
                    y + static_cast<std::size_t>(begin) * width,
                    end - begin,
                    width);
  });
}

}
