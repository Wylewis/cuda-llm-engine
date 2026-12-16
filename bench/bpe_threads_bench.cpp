// Cuanto gana el tokenizador con varios hilos, al aprender los merges del corpus
// y al codificarlo entero, y en que paso se va el tiempo con cada cantidad.

#include <chrono>
#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

#include "bench/bpe_corpus.h"
#include "bench/engine_model.h"
#include "bench/harness.h"
#include "src/engine/thread_pool.h"
#include "src/tokenizer/bpe.h"
#include "src/tokenizer/bpe_threads.h"

namespace {

struct Row {
  int threads;
  double train_s;
  double encode_s;
  // De una corrida aparte, con el reloj alrededor de cada paso.
  double count_s;
  double select_s;
  double replace_s;
};

// El lazo de bpe::train con hilos, con el reloj alrededor de cada paso.
bool time_steps(const std::string& text,
                const std::vector<bpe::Merge>& expected,
                engine::ThreadPool& pool,
                Row& row) {
  using Clock = std::chrono::steady_clock;
  const auto seconds = [](Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double>(to - from).count();
  };
  bpe::SplitTokens tokens(bpe::bytes_to_tokens(text), pool.threads());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    const int vocab_size = bpe::BYTE_TOKENS + static_cast<int>(i);
    const Clock::time_point start = Clock::now();
    tokens.count_pairs(vocab_size, pool);
    const Clock::time_point counted = Clock::now();
    const bpe::PairCount best = tokens.select(vocab_size, pool);
    const Clock::time_point selected = Clock::now();
    tokens.replace(best.pair, static_cast<bpe::Token>(vocab_size), pool);
    const Clock::time_point replaced = Clock::now();
    if (best.pair != expected[i]) {
      return false;
    }
    row.count_s += seconds(start, counted);
    row.select_s += seconds(counted, selected);
    row.replace_s += seconds(selected, replaced);
  }
  return true;
}

}

int main(int argc, char** argv) {
  std::string corpus_path = "data/corpus.txt";
  const bench::Options options = bench::parse_options(
      argc, argv, {{"--corpus", "ARCHIVO", "texto que se usa (data/corpus.txt)", &corpus_path}});
  const std::string text = bench::load_corpus(options, corpus_path);
  const std::vector<int> merge_counts =
      options.quick ? std::vector<int>{8, 16} : std::vector<int>{256, 512, 768};
  const int most = merge_counts.back();
  const std::vector<int> thread_counts = bench::thread_counts(options);

  bench::Report report("bpe_threads",
                       "cuanto gana el tokenizador con varios hilos",
                       options,
                       bench::host_environment());

  std::vector<bpe::Merge> expected;
  const bench::Stats train_seq = bench::measure_cpu(options, [&] {
    expected = bpe::train(text, most);
  });
  report.add("train_cpu_seq", "merges=" + std::to_string(most) + " threads=1", train_seq);
  const bpe::Tokenizer tokenizer(expected);
  std::vector<bpe::Token> expected_tokens;
  const bench::Stats encode_seq = bench::measure_cpu(options, [&] {
    expected_tokens = tokenizer.encode(text);
  });
  report.add("encode_cpu_seq", "merges=" + std::to_string(most) + " threads=1", encode_seq);

  std::vector<Row> rows;
  for (const int threads : thread_counts) {
    engine::ThreadPool pool(threads);
    const std::string suffix = " threads=" + std::to_string(threads);
    Row row{threads, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (const int merge_count : merge_counts) {
      // El barrido de hilos va con todos los merges; los demas, con todos los hilos.
      if (merge_count != most && threads != thread_counts.back()) {
        continue;
      }
      std::vector<bpe::Merge> merges;
      const bench::Stats stats = bench::measure_cpu(options, [&] {
        merges = bpe::train(text, merge_count, pool);
      });
      const std::vector<bpe::Merge> first(expected.begin(), expected.begin() + merge_count);
      if (merges != first) {
        std::fprintf(stderr, "con %d hilos los merges no son los mismos\n", threads);
        return 1;
      }
      report.add("train_cpu_mt", "merges=" + std::to_string(merge_count) + suffix, stats);
      row.train_s = stats.median_us / 1e6;
    }
    std::vector<bpe::Token> tokens;
    const bench::Stats stats = bench::measure_cpu(options, [&] {
      tokens = bpe::encode(tokenizer, text, pool);
    });
    if (tokens != expected_tokens) {
      std::fprintf(stderr, "con %d hilos los tokens no son los mismos\n", threads);
      return 1;
    }
    report.add("encode_cpu_mt", "merges=" + std::to_string(most) + suffix, stats);
    row.encode_s = stats.median_us / 1e6;
    if (!time_steps(text, expected, pool, row)) {
      std::fprintf(stderr, "el entrenamiento paso a paso no aprende los mismos merges\n");
      return 1;
    }
    rows.push_back(row);
  }

  const double megabytes = static_cast<double>(text.size()) / 1e6;
  std::printf(
      "\n%d merges de %.1f MB. Un hilo, sin repartir: aprender %.2f s, codificar %.2f MB/s\n",
      most,
      megabytes,
      train_seq.median_us / 1e6,
      megabytes / (encode_seq.median_us / 1e6));
  std::printf("%8s %12s %8s %14s %8s | %10s %10s %10s\n",
              "hilos",
              "aprender, s",
              "veces",
              "codificar MB/s",
              "veces",
              "contar, s",
              "elegir, s",
              "reempl., s");
  for (const Row& row : rows) {
    std::printf("%8d %12.3f %8.2f %14.1f %8.2f | %10.3f %10.3f %10.3f\n",
                row.threads,
                row.train_s,
                train_seq.median_us / 1e6 / row.train_s,
                megabytes / row.encode_s,
                encode_seq.median_us / 1e6 / row.encode_s,
                row.count_s,
                row.select_s,
                row.replace_s);
  }
  if (options.quick) {
    std::printf("aviso: --quick usa un texto inventado de %zu bytes, no el corpus\n", text.size());
  }
  return 0;
}
