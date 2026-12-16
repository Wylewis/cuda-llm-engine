#include "src/tokenizer/gpu_bpe.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

#include "cuda_compat.h"
#include "src/engine/gpu_buffer.h"

namespace bpe::gpu {

namespace {

using engine::gpu::Buffer;

constexpr int THREADS = BY_BACKEND(256, 32);
// Tokens seguidos que recorre cada hilo, y los que recorre un bloque.
constexpr int STRIP = 16;
constexpr int CHUNK = THREADS * STRIP;
// Contadores que mira cada hilo al buscar el par mas frecuente.
constexpr int SELECT_STRIP = 32;

__device__ inline int smaller(int a, int b) {
  return a < b ? a : b;
}

// Un candidato en un solo numero: gana el de mas apariciones y, si empatan, el
// par menor. Cero es ninguno.
__device__ inline unsigned long long pack(unsigned count, unsigned index) {
  return (static_cast<unsigned long long>(count) << 32) | (UINT_MAX - index);
}

__global__ void count_pairs_kernel(const Token* tokens, int count, int vocab, unsigned* counts) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i + 1 < count) {
    atomicAdd(&counts[tokens[i] * vocab + tokens[i + 1]], 1u);
  }
}

// Cada bloque deja el mejor par de su tramo de la tabla.
__global__ void select_kernel(const unsigned* counts, int vocab, unsigned long long* best) {
  __shared__ unsigned long long lane_best[THREADS];
  const int tid = threadIdx.x;
  const int begin = (blockIdx.x * THREADS + tid) * SELECT_STRIP;
  const int end = smaller(begin + SELECT_STRIP, vocab * vocab);
  unsigned long long local = 0;
  for (int i = begin; i < end; ++i) {
    const unsigned count = counts[i];
    // Primero lo barato: casi ningun contador le gana al mejor que ya se vio.
    if (count > 0 && pack(count, i) > local && i / vocab != END_OF_TEXT &&
        i % vocab != END_OF_TEXT) {
      local = pack(count, i);
    }
  }
  lane_best[tid] = local;
  __syncthreads();
  // Un torneo: en cada ronda quedan la mitad.
  for (int half = THREADS / 2; half > 0; half /= 2) {
    if (tid < half && lane_best[tid + half] > lane_best[tid]) {
      lane_best[tid] = lane_best[tid + half];
    }
    __syncthreads();
  }
  if (tid == 0) {
    best[blockIdx.x] = lane_best[0];
  }
}

// Si el token i se fusiona con el que le sigue. En una racha como "aaa", con el
// par "aa", solo empiezan una fusion los que estan a distancia par del comienzo.
__device__ inline bool starts_merge(const Token* tokens, int count, int i, Merge pair) {
  if (i < 0 || i + 1 >= count || tokens[i] != pair.left || tokens[i + 1] != pair.right) {
    return false;
  }
  if (pair.left != pair.right) {
    return true;
  }
  int first = i;
  while (first > 0 && tokens[first - 1] == pair.left) {
    --first;
  }
  return (i - first) % 2 == 0;
}

// Cuantos tokens de cada tramo quedan despues del merge.
__global__ void count_kept_kernel(const Token* tokens, int count, Merge pair, int* kept) {
  __shared__ int thread_kept[THREADS];
  const int tid = threadIdx.x;
  const int begin = blockIdx.x * CHUNK + tid * STRIP;
  const int end = smaller(begin + STRIP, count);
  bool previous = starts_merge(tokens, count, begin - 1, pair);
  int local = 0;
  for (int i = begin; i < end; ++i) {
    // Se va solo el segundo de cada fusion.
    local += previous ? 0 : 1;
    previous = starts_merge(tokens, count, i, pair);
  }
  thread_kept[tid] = local;
  __syncthreads();
  for (int half = THREADS / 2; half > 0; half /= 2) {
    if (tid < half) {
      thread_kept[tid] += thread_kept[tid + half];
    }
    __syncthreads();
  }
  if (tid == 0) {
    kept[blockIdx.x] = thread_kept[0];
  }
}

// Suma de prefijos en la memoria compartida: values[t] pasa a ser la suma de los
// anteriores a t, y devuelve la de todos.
__device__ inline int exclusive_scan(int* values, int* scratch) {
  const int tid = threadIdx.x;
  for (int distance = 1; distance < THREADS; distance *= 2) {
    scratch[tid] = values[tid] + (tid >= distance ? values[tid - distance] : 0);
    __syncthreads();
    values[tid] = scratch[tid];
    __syncthreads();
  }
  const int total = values[THREADS - 1];
  const int before = tid > 0 ? values[tid - 1] : 0;
  __syncthreads();
  values[tid] = before;
  __syncthreads();
  return total;
}

// Donde empieza cada tramo en el texto nuevo. Un solo bloque: cada hilo suma un
// grupo de tramos, se suman los grupos y cada uno reparte el suyo. Al final de
// todo queda la longitud del texto nuevo.
__global__ void scan_kernel(int* kept, int chunks) {
  __shared__ int sums[THREADS];
  __shared__ int scratch[THREADS];
  const int tid = threadIdx.x;
  const int group = (chunks + THREADS - 1) / THREADS;
  const int begin = smaller(tid * group, chunks);
  const int end = smaller(begin + group, chunks);
  int sum = 0;
  for (int i = begin; i < end; ++i) {
    sum += kept[i];
  }
  sums[tid] = sum;
  __syncthreads();
  const int total = exclusive_scan(sums, scratch);
  int offset = sums[tid];
  for (int i = begin; i < end; ++i) {
    const int value = kept[i];
    kept[i] = offset;
    offset += value;
  }
  __syncthreads();
  if (tid == 0) {
    kept[chunks] = total;
  }
}

// Escribe el texto nuevo. Con `counts`, ademas corrige la tabla: resta los pares
// viejos que tocaba una fusion y suma los nuevos que tienen el token nuevo. El
// par fusionado no se resta: desaparece entero y se pone en cero aparte.
__global__ void write_kernel(const Token* tokens,
                             int count,
                             Merge pair,
                             Token merged,
                             const int* offsets,
                             Token* out,
                             unsigned* counts,
                             int vocab) {
  __shared__ int positions[THREADS];
  __shared__ int scratch[THREADS];
  const int tid = threadIdx.x;
  const int begin = blockIdx.x * CHUNK + tid * STRIP;
  const int end = smaller(begin + STRIP, count);

  Token kept[STRIP];
  int size = 0;
  bool previous = starts_merge(tokens, count, begin - 1, pair);
  bool current = starts_merge(tokens, count, begin, pair);
  bool next = starts_merge(tokens, count, begin + 1, pair);
  for (int i = begin; i < end; ++i) {
    const bool after = starts_merge(tokens, count, i + 2, pair);
    if (!previous) {
      kept[size++] = current ? merged : tokens[i];
    }
    if (counts != nullptr && i + 1 < count) {
      const int left = tokens[i];
      const int right = tokens[i + 1];
      if ((previous || next) && !current) {
        atomicAdd(&counts[left * vocab + right], UINT_MAX);  // restar uno
      }
      if (!previous) {
        const int follower = current ? i + 2 : i + 1;
        const bool follower_merges = current ? after : next;
        if (follower < count && (current || follower_merges)) {
          const int new_left = current ? merged : left;
          const int new_right = follower_merges ? merged : tokens[follower];
          atomicAdd(&counts[new_left * vocab + new_right], 1u);
        }
      }
    }
    previous = current;
    current = next;
    next = after;
  }

  positions[tid] = size;
  __syncthreads();
  exclusive_scan(positions, scratch);
  Token* const target = out + offsets[blockIdx.x] + positions[tid];
  for (int i = 0; i < size; ++i) {
    target[i] = kept[i];
  }
}

int blocks_for(int count, int per_block) {
  return (count + per_block - 1) / per_block;
}

// Un texto en la GPU que se va acortando, y la tabla de sus pares si hace falta.
class Text {
 public:
  Text(std::string_view text, int vocab)
      : count_(checked_size(text)),
        vocab_(vocab),
        tokens_(text.size()),
        other_(text.size()),
        offsets_(static_cast<std::size_t>(blocks_for(count_, CHUNK)) + 1) {
    const std::vector<Token> host = bytes_to_tokens(text);
    tokens_.upload(host.data(), host.size());
    if (vocab > 0) {
      const std::size_t stride = static_cast<std::size_t>(vocab);
      counts_ = Buffer<unsigned>(stride * stride);
      best_ = Buffer<unsigned long long>(
          static_cast<std::size_t>(blocks_for(vocab * vocab, THREADS * SELECT_STRIP)));
    }
  }

  void count_pairs() {
    CHECK(cudaMemset(counts_.data(), 0, counts_.size() * sizeof(unsigned)));
    if (count_ > 1) {
      launch(count_pairs_kernel,
             dim3(blocks_for(count_, THREADS)),
             dim3(THREADS),
             tokens_.data(),
             count_,
             vocab_,
             counts_.data());
      CHECK(cudaGetLastError());
    }
  }

  PairCount select() {
    std::vector<unsigned long long> best(best_.size());
    launch(select_kernel,
           dim3(static_cast<int>(best.size())),
           dim3(THREADS),
           counts_.data(),
           vocab_,
           best_.data());
    CHECK(cudaGetLastError());
    best_.download(best.data(), best.size());
    const unsigned long long winner = *std::max_element(best.begin(), best.end());
    if (winner == 0) {
      return {{0, 0}, 0};
    }
    const unsigned index = UINT_MAX - static_cast<unsigned>(winner & UINT_MAX);
    return {{static_cast<Token>(index / vocab_), static_cast<Token>(index % vocab_)},
            static_cast<std::uint32_t>(winner >> 32)};
  }

  void replace(Merge pair, Token merged, bool update_counts) {
    if (count_ == 0) {
      return;
    }
    const int chunks = blocks_for(count_, CHUNK);
    launch(count_kept_kernel,
           dim3(chunks),
           dim3(THREADS),
           tokens_.data(),
           count_,
           pair,
           offsets_.data());
    CHECK(cudaGetLastError());
    launch(scan_kernel, dim3(1), dim3(THREADS), offsets_.data(), chunks);
    CHECK(cudaGetLastError());
    launch(write_kernel,
           dim3(chunks),
           dim3(THREADS),
           tokens_.data(),
           count_,
           pair,
           merged,
           offsets_.data(),
           other_.data(),
           update_counts ? counts_.data() : nullptr,
           vocab_);
    CHECK(cudaGetLastError());
    if (update_counts) {
      CHECK(cudaMemset(counts_.data() + pair.left * vocab_ + pair.right, 0, sizeof(unsigned)));
    }
    CHECK(cudaMemcpy(&count_, offsets_.data() + chunks, sizeof(int), cudaMemcpyDeviceToHost));
    std::swap(tokens_, other_);
  }

  std::vector<Token> download() const {
    std::vector<Token> tokens(static_cast<std::size_t>(count_));
    tokens_.download(tokens.data(), tokens.size());
    return tokens;
  }

 private:
  static int checked_size(std::string_view text) {
    if (text.size() > static_cast<std::size_t>(INT_MAX - CHUNK)) {
      throw std::length_error("bpe::gpu: el texto tiene mas de 2 GB");
    }
    return static_cast<int>(text.size());
  }

  int count_;
  int vocab_;
  Buffer<Token> tokens_;
  Buffer<Token> other_;
  Buffer<int> offsets_;
  Buffer<unsigned> counts_;
  Buffer<unsigned long long> best_;
};

// El lazo de entrenamiento. `timed(paso, trabajo)` hace cada paso.
template <class Timed>
std::vector<Merge> run_training(Text& text, int merge_count, Counting counting, Timed&& timed) {
  std::vector<Merge> merges;
  while (static_cast<int>(merges.size()) < merge_count) {
    if (counting == Counting::Recount || merges.empty()) {
      timed(&StepTimes::count, [&] {
        text.count_pairs();
      });
    }
    PairCount best{{0, 0}, 0};
    timed(&StepTimes::select, [&] {
      best = text.select();
    });
    if (best.count < 2) {
      break;
    }
    const Token merged = static_cast<Token>(BYTE_TOKENS + merges.size());
    timed(&StepTimes::replace, [&] {
      text.replace(best.pair, merged, counting == Counting::Update);
    });
    merges.push_back(best.pair);
  }
  return merges;
}

int checked_vocab(int merge_count) {
  if (merge_count < 0 || BYTE_TOKENS + merge_count > MAX_VOCAB_SIZE) {
    throw std::invalid_argument("bpe::gpu::train: merge_count fuera de rango");
  }
  return BYTE_TOKENS + merge_count;
}

}

std::vector<Merge> train(std::string_view text,
                         int merge_count,
                         std::vector<Token>* encoded,
                         Counting counting) {
  Text tokens(text, checked_vocab(merge_count));
  const std::vector<Merge> merges =
      run_training(tokens, merge_count, counting, [](double StepTimes::*, const auto& work) {
        work();
      });
  if (encoded != nullptr) {
    *encoded = tokens.download();
  }
  return merges;
}

std::vector<Token> encode(const Tokenizer& tokenizer, std::string_view text) {
  Text tokens(text, 0);
  const std::vector<Merge>& merges = tokenizer.merges();
  for (std::size_t i = 0; i < merges.size(); ++i) {
    tokens.replace(merges[i], static_cast<Token>(BYTE_TOKENS + i), false);
  }
  return tokens.download();
}

StepTimes time_steps(std::string_view text, int merge_count, Counting counting) {
  using Clock = std::chrono::steady_clock;
  Text tokens(text, checked_vocab(merge_count));
  StepTimes times;
  run_training(tokens, merge_count, counting, [&times](double StepTimes::* step, const auto& work) {
    CHECK(cudaDeviceSynchronize());
    const Clock::time_point start = Clock::now();
    work();
    CHECK(cudaDeviceSynchronize());
    times.*step += std::chrono::duration<double>(Clock::now() - start).count();
  });
  return times;
}

}
