// El tokenizador en la GPU: cuanto tarda en aprender los merges del corpus de
// dos maneras, en que paso se va el tiempo, y desde que tamano de texto conviene
// codificar ahi. Los tiempos incluyen copiar el texto y traer el resultado.

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <map>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "cuda_compat.h"
#include "bench/bpe_corpus.h"
#include "bench/gpu_clock.h"
#include "bench/harness.h"
#include "src/engine/thread_pool.h"
#include "src/tokenizer/bpe.h"
#include "src/tokenizer/bpe_threads.h"
#include "src/tokenizer/gpu_bpe.h"

int main(int argc, char** argv) {
  using bpe::gpu::Counting;
  std::string corpus_path = "data/corpus.txt";
  const bench::Options options = bench::parse_options(
      argc, argv, {{"--corpus", "ARCHIVO", "texto que se usa (data/corpus.txt)", &corpus_path}});
  const std::string text =
      bench::load_corpus(options, corpus_path).substr(0, options.quick ? 4096 : std::string::npos);
  const std::vector<int> merge_counts =
      options.quick ? std::vector<int>{2, 4} : std::vector<int>{256, 512, 768};
  const int most = merge_counts.back();
  const int threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  engine::ThreadPool pool(threads);

  bench::Report report("gpu_bpe",
                       "cuanto tarda el tokenizador en la GPU y desde que tamano conviene",
                       options,
                       bench::gpu_environment());

  const std::pair<const char*, Counting> variants[] = {{"train_gpu_recount", Counting::Recount},
                                                       {"train_gpu_update", Counting::Update}};
  const std::vector<bpe::Merge> expected = bpe::train(text, most, pool);
  std::map<std::pair<std::string, int>, double> train_us;
  for (const int merge_count : merge_counts) {
    const std::string params = "merges=" + std::to_string(merge_count);
    const bench::Stats on_cpu = bench::measure_cpu(options, [&] {
      bpe::train(text, merge_count, pool);
    });
    report.add("train_cpu_mt", params, on_cpu);
    train_us[{"train_cpu_mt", merge_count}] = on_cpu.median_us;
    for (const auto& [name, counting] : variants) {
      std::vector<bpe::Merge> merges;
      const bench::Stats stats = bench::measure_cpu(options, [&, counting = counting] {
        merges = bpe::gpu::train(text, merge_count, nullptr, counting);
      });
      if (!std::equal(merges.begin(), merges.end(), expected.begin()) ||
          static_cast<int>(merges.size()) != merge_count) {
        std::fprintf(stderr, "%s: los merges no son los de la CPU\n", name);
        return 1;
      }
      report.add(name, params, stats);
      train_us[{name, merge_count}] = stats.median_us;
    }
  }

  // De lo que ocupa un prompt al texto entero, de a ocho veces.
  const bpe::Tokenizer tokenizer(expected);
  std::vector<std::size_t> sizes;
  for (std::size_t size = 256; size < text.size(); size *= 8) {
    sizes.push_back(size);
  }
  sizes.push_back(text.size());

  struct EncodeRow {
    std::size_t bytes;
    double seq_us;
    double mt_us;
    double gpu_us;
  };

  std::vector<EncodeRow> rows;
  for (const std::size_t size : sizes) {
    const std::string_view prefix = std::string_view(text).substr(0, size);
    const std::string params = "bytes=" + std::to_string(size);
    std::vector<bpe::Token> one;
    std::vector<bpe::Token> many;
    std::vector<bpe::Token> gpu;
    const bench::Stats seq = bench::measure_cpu(options, [&] {
      one = tokenizer.encode(prefix);
    });
    const bench::Stats mt = bench::measure_cpu(options, [&] {
      many = bpe::encode(tokenizer, prefix, pool);
    });
    const bench::Stats on_gpu = bench::measure_cpu(options, [&] {
      gpu = bpe::gpu::encode(tokenizer, prefix);
    });
    if (many != one || gpu != one) {
      std::fprintf(stderr, "%s: los tokens no son los mismos\n", params.c_str());
      return 1;
    }
    report.add("encode_cpu_seq", params, seq);
    report.add("encode_cpu_mt", params, mt);
    report.add("encode_gpu", params, on_gpu);
    rows.push_back({size, seq.median_us, mt.median_us, on_gpu.median_us});
  }

  std::printf("\naprender, medianas en segundos\n%8s %14s %14s %14s\n",
              "merges",
              (std::to_string(threads) + " hilos").c_str(),
              "GPU, contando",
              "corrigiendo");
  for (const int merge_count : merge_counts) {
    std::printf("%8d %14.3f %14.3f %14.3f\n",
                merge_count,
                train_us.at({"train_cpu_mt", merge_count}) / 1e6,
                train_us.at({variants[0].first, merge_count}) / 1e6,
                train_us.at({variants[1].first, merge_count}) / 1e6);
  }
  std::printf(
      "\nuna corrida aparte de %d merges, esperando a la GPU despues de cada paso\n"
      "%-18s %10s %10s %10s\n",
      most,
      "",
      "contar, s",
      "elegir, s",
      "reempl., s");
  for (const auto& [name, counting] : variants) {
    const bpe::gpu::StepTimes times = bpe::gpu::time_steps(text, most, counting);
    std::printf("%-18s %10.3f %10.3f %10.3f\n", name, times.count, times.select, times.replace);
  }
  std::printf("\ncodificar, medianas en MB/s\n%10s %12s %12s %12s\n",
              "bytes",
              "1 hilo",
              (std::to_string(threads) + " hilos").c_str(),
              "GPU");
  for (const EncodeRow& row : rows) {
    const double bytes = static_cast<double>(row.bytes);
    std::printf("%10zu %12.2f %12.2f %12.2f\n",
                row.bytes,
                bytes / row.seq_us,
                bytes / row.mt_us,
                bytes / row.gpu_us);
  }
  if (options.quick) {
    std::printf("aviso: --quick usa un texto inventado de %zu bytes, no el corpus\n", text.size());
  }
  if (!BY_BACKEND(true, false)) {
    std::printf("aviso: esto es la emulacion en CPU; sus tiempos no dicen nada de una GPU\n");
  }
  return 0;
}
