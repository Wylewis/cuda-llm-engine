// A que velocidad se codifica y se decodifica un texto, desde un prompt hasta
// el corpus entero. Codificar aplica los merges en orden, una pasada por merge.

#include <cstddef>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

#include "bench/bpe_corpus.h"
#include "bench/harness.h"
#include "src/tokenizer/bpe.h"

struct Row {
  std::size_t bytes;
  std::size_t tokens;
  double encode_us;
  double decode_us;
};

int main(int argc, char** argv) {
  std::string corpus_path = "data/corpus.txt";
  const bench::Options options = bench::parse_options(
      argc,
      argv,
      {{"--corpus", "ARCHIVO", "texto que se codifica (data/corpus.txt)", &corpus_path}});
  const std::string text = bench::load_corpus(options, corpus_path);
  const int merge_count = options.quick ? 16 : 768;

  std::printf("aprendiendo %d merges de %zu bytes\n", merge_count, text.size());
  const bpe::Tokenizer tokenizer(bpe::train(text, merge_count));
  if (static_cast<int>(tokenizer.merges().size()) != merge_count) {
    std::fprintf(stderr, "el texto solo dio %zu merges\n", tokenizer.merges().size());
    return 1;
  }

  // De 256 bytes, lo que ocupa un prompt, al texto entero, de a cuatro veces.
  std::vector<std::size_t> sizes;
  const std::size_t largest = options.quick ? 4096 : text.size();
  for (std::size_t size = 256; size < largest; size *= 4) {
    sizes.push_back(size);
  }
  sizes.push_back(largest);

  bench::Report report("bpe_encode",
                       "a que velocidad se codifica y se decodifica un texto, segun su tamano",
                       options,
                       bench::host_environment());

  std::vector<Row> rows;
  for (const std::size_t size : sizes) {
    const std::string_view prefix = std::string_view(text).substr(0, size);
    const std::string params = "bytes=" + std::to_string(size);

    std::vector<bpe::Token> tokens;
    const bench::Stats encode = bench::measure_cpu(options, [&] {
      tokens = tokenizer.encode(prefix);
    });
    std::string decoded;
    const bench::Stats decode = bench::measure_cpu(options, [&] {
      decoded = tokenizer.decode(tokens);
    });

    // En la misma corrida se comprueba que lo codificado vuelve identico.
    if (decoded != prefix) {
      std::fprintf(stderr, "%s: decodificar no devuelve el texto original\n", params.c_str());
      return 1;
    }

    report.add("encode_cpu_seq", params, encode);
    report.add("decode_cpu_seq", params, decode);
    rows.push_back({size, tokens.size(), encode.median_us, decode.median_us});
  }

  std::printf("\nmedianas; 1 MB = 1 000 000 bytes\n");
  std::printf("%10s %10s %16s %14s %14s\n",
              "bytes",
              "tokens",
              "bytes por token",
              "encode MB/s",
              "decode MB/s");
  for (const Row& row : rows) {
    std::printf("%10zu %10zu %16.2f %14.2f %14.1f\n",
                row.bytes,
                row.tokens,
                static_cast<double>(row.bytes) / static_cast<double>(row.tokens),
                static_cast<double>(row.bytes) / row.encode_us,
                static_cast<double>(row.bytes) / row.decode_us);
  }
  if (options.quick) {
    std::printf("aviso: --quick usa un texto inventado y %d merges, no el corpus\n", merge_count);
  }
  return 0;
}
