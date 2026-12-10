// Cuanto tarda aprender los merges del corpus. Es la parte cara del
// tokenizador: cada merge recorre el texto entero para contar los pares y otra
// vez para reemplazar el elegido.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "bench/bpe_corpus.h"
#include "bench/harness.h"
#include "src/tokenizer/bpe.h"

struct Row {
  int merges;
  double seconds;
  std::size_t tokens;
};

struct Breakdown {
  double count_s = 0.0;
  double select_s = 0.0;
  double replace_s = 0.0;
  // visited[k]: suma de la longitud del texto antes de cada uno de los primeros
  // k merges, es decir, los tokens que recorre cada pasada para aprenderlos.
  std::vector<double> visited = {0.0};
  std::vector<bpe::Merge> merges;
};

// El lazo de bpe::train repetido con el reloj alrededor de cada paso, para ver
// en cual se va el tiempo. Es una sola corrida: orienta, no reemplaza a las
// medianas.
Breakdown train_step_by_step(const std::string& text, int merge_count) {
  using Clock = std::chrono::steady_clock;
  const int vocab_size = bpe::BYTE_TOKENS + merge_count;
  std::vector<bpe::Token> tokens = bpe::bytes_to_tokens(text);
  std::size_t count = tokens.size();
  std::vector<std::uint32_t> counts;
  Breakdown breakdown;
  for (int i = 0; i < merge_count; ++i) {
    const Clock::time_point start = Clock::now();
    bpe::count_pairs(tokens.data(), count, vocab_size, counts);
    const Clock::time_point counted = Clock::now();
    const bpe::PairCount best = bpe::most_frequent_pair(counts, vocab_size);
    const Clock::time_point selected = Clock::now();
    if (best.count < 2) {
      break;
    }
    breakdown.visited.push_back(breakdown.visited.back() + static_cast<double>(count));
    const bpe::Token merged = static_cast<bpe::Token>(bpe::BYTE_TOKENS + i);
    count = bpe::replace_pair(tokens.data(), count, best.pair, merged);
    const Clock::time_point replaced = Clock::now();

    breakdown.count_s += std::chrono::duration<double>(counted - start).count();
    breakdown.select_s += std::chrono::duration<double>(selected - counted).count();
    breakdown.replace_s += std::chrono::duration<double>(replaced - selected).count();
    breakdown.merges.push_back(best.pair);
  }
  return breakdown;
}

void print_step(const char* name, double seconds, const Breakdown& breakdown, bool per_token) {
  const double total = breakdown.count_s + breakdown.select_s + breakdown.replace_s;
  std::printf("  %-18s %8.3f s %6.1f %%", name, seconds, 100.0 * seconds / total);
  if (per_token) {
    std::printf(" %8.2f ns por token", 1e9 * seconds / breakdown.visited.back());
  }
  std::printf("\n");
}

int main(int argc, char** argv) {
  std::string corpus_path = "data/corpus.txt";
  const bench::Options options =
      bench::parse_options(argc,
                           argv,
                           {{"--corpus",
                             "ARCHIVO",
                             "texto del que se aprenden los merges (data/corpus.txt)",
                             &corpus_path}});
  const std::string text = bench::load_corpus(options, corpus_path);
  const std::vector<int> merge_counts =
      options.quick ? std::vector<int>{8, 16} : std::vector<int>{256, 512, 768};

  bench::Report report("bpe_train",
                       "cuanto tarda aprender los merges del corpus",
                       options,
                       bench::host_environment());

  std::vector<Row> rows;
  std::vector<bpe::Merge> previous;
  for (const int merge_count : merge_counts) {
    std::vector<bpe::Merge> merges;
    std::vector<bpe::Token> encoded;
    const bench::Stats stats = bench::measure_cpu(options, [&] {
      merges = bpe::train(text, merge_count, &encoded);
    });

    // Un entrenamiento que aprende mal tambien puede ser rapido: en la misma
    // corrida se comprueba que salieron todos los merges, que son los mismos
    // que con menos merges y que el texto codificado vuelve identico.
    if (static_cast<int>(merges.size()) != merge_count) {
      std::fprintf(stderr, "el texto solo dio %zu de %d merges\n", merges.size(), merge_count);
      return 1;
    }
    if (!std::equal(previous.begin(), previous.end(), merges.begin())) {
      std::fprintf(stderr, "%d merges no empiezan igual que %zu\n", merge_count, previous.size());
      return 1;
    }
    if (bpe::Tokenizer(merges).decode(encoded) != text) {
      std::fprintf(stderr, "con %d merges el texto codificado no vuelve identico\n", merge_count);
      return 1;
    }
    previous = merges;

    report.add("cpu_seq", "merges=" + std::to_string(merge_count), stats);
    rows.push_back({merge_count, stats.median_us / 1e6, encoded.size()});
  }

  const int most = merge_counts.back();
  const Breakdown breakdown = train_step_by_step(text, most);
  if (breakdown.merges != previous) {
    std::fprintf(stderr, "el entrenamiento paso a paso no aprende los mismos merges\n");
    return 1;
  }

  std::printf("\ntexto de %zu bytes; medianas\n", text.size());
  std::printf("recorridos: suma de la longitud del texto, en tokens, antes de cada merge\n");
  std::printf("%8s %10s %14s %10s %12s %14s %14s\n",
              "merges",
              "segundos",
              "ms por merge",
              "tokens",
              "bytes/token",
              "recorridos",
              "ns/recorrido");
  for (const Row& row : rows) {
    const double visited = breakdown.visited[static_cast<std::size_t>(row.merges)];
    std::printf("%8d %10.3f %14.3f %10zu %12.2f %14.0f %14.2f\n",
                row.merges,
                row.seconds,
                1000.0 * row.seconds / row.merges,
                row.tokens,
                static_cast<double>(text.size()) / static_cast<double>(row.tokens),
                visited,
                1e9 * row.seconds / visited);
  }

  std::printf("\nuna corrida aparte de %d merges, con el reloj alrededor de cada paso\n", most);
  print_step("contar los pares", breakdown.count_s, breakdown, true);
  print_step("elegir el par", breakdown.select_s, breakdown, false);
  print_step("reemplazarlo", breakdown.replace_s, breakdown, true);

  if (options.quick) {
    std::printf("aviso: --quick usa un texto inventado de %zu bytes, no el corpus\n", text.size());
  }
  return 0;
}
