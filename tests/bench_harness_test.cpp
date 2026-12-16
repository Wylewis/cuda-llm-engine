#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "bench/harness.h"
#include "expect.h"

namespace {

bool near(double actual, double expected) {
  return std::fabs(actual - expected) < 1e-9;
}

// Un reloj falso, donde cada operacion cuesta un tiempo fijo, deja comprobar
// la calibracion sin depender de la velocidad de la maquina.
struct FakeClock {
  double us_per_operation;
  std::vector<long> batches;

  double operator()(long iterations) {
    batches.push_back(iterations);
    return us_per_operation * static_cast<double>(iterations);
  }
};

bench::Environment sample_environment() {
  bench::Environment environment;
  environment.backend = "GPU (nvcc)";
  environment.device = "RTX 3060 Ti";
  environment.cuda = "12.1";
  environment.driver = "596.49";
  environment.cpu = "Ryzen 7, 8 nucleos";
  environment.threads = 16;
  environment.compiler = "g++ 10.5.0";
  environment.build = "Release";
  return environment;
}

std::vector<std::string> read_lines(const std::string& path) {
  std::vector<std::string> lines;
  std::ifstream file(path);
  for (std::string line; std::getline(file, line);) {
    lines.push_back(line);
  }
  return lines;
}

void test_summarize() {
  const bench::Stats odd = bench::summarize({5.0, 1.0, 3.0}, 7);
  EXPECT_TRUE(odd.runs == 3);
  EXPECT_TRUE(odd.iterations == 7);
  EXPECT_TRUE(near(odd.min_us, 1.0));
  EXPECT_TRUE(near(odd.q1_us, 2.0));
  EXPECT_TRUE(near(odd.median_us, 3.0));
  EXPECT_TRUE(near(odd.q3_us, 4.0));
  EXPECT_TRUE(near(odd.max_us, 5.0));

  // Con una cantidad par la mediana cae entre los dos valores del medio.
  const bench::Stats even = bench::summarize({4.0, 1.0, 3.0, 2.0}, 1);
  EXPECT_TRUE(near(even.q1_us, 1.75));
  EXPECT_TRUE(near(even.median_us, 2.5));
  EXPECT_TRUE(near(even.q3_us, 3.25));

  const bench::Stats single = bench::summarize({2.5}, 1);
  EXPECT_TRUE(near(single.min_us, 2.5));
  EXPECT_TRUE(near(single.q1_us, 2.5));
  EXPECT_TRUE(near(single.median_us, 2.5));
  EXPECT_TRUE(near(single.q3_us, 2.5));
  EXPECT_TRUE(near(single.max_us, 2.5));
}

void test_measure_repeats_short_operations() {
  bench::Options options;
  options.runs = 20;
  options.warmup = 3;
  options.min_batch_us = 1000.0;
  FakeClock clock{2.0, {}};

  const bench::Stats stats = bench::measure(options, clock);

  // A 2 us por operacion hacen falta 512 para que el lote llegue a 1000 us.
  EXPECT_TRUE(stats.iterations == 512);
  EXPECT_TRUE(stats.runs == 20);
  EXPECT_TRUE(near(stats.min_us, 2.0));
  EXPECT_TRUE(near(stats.median_us, 2.0));
  EXPECT_TRUE(near(stats.max_us, 2.0));

  // 1 de arranque, 10 de calibracion (1, 2, 4, ..., 512), 3 de calentamiento y 20 medidas.
  EXPECT_TRUE(clock.batches.size() == 34);
  EXPECT_TRUE(clock.batches[0] == 1);
  EXPECT_TRUE(clock.batches[1] == 1);
  EXPECT_TRUE(clock.batches[10] == 512);
  bool measured_with_calibrated_size = true;
  for (std::size_t i = 11; i < clock.batches.size(); ++i) {
    measured_with_calibrated_size = measured_with_calibrated_size && clock.batches[i] == 512;
  }
  EXPECT_TRUE(measured_with_calibrated_size);
}

void test_measure_does_not_repeat_long_operations() {
  bench::Options options;
  options.runs = 10;
  options.warmup = 2;
  options.min_batch_us = 1000.0;
  FakeClock clock{5000.0, {}};

  const bench::Stats stats = bench::measure(options, clock);

  EXPECT_TRUE(stats.iterations == 1);
  EXPECT_TRUE(near(stats.median_us, 5000.0));
  // 1 de arranque, 1 de calibracion, 2 de calentamiento y 10 medidas.
  EXPECT_TRUE(clock.batches.size() == 14);
}

void test_parse_options() {
  char program[] = "bench";
  char runs[] = "--runs";
  char twelve[] = "12";
  char min_batch[] = "--min-batch-ms";
  char half[] = "0.5";
  char csv[] = "--csv";
  char path[] = "out.csv";
  char* arguments[] = {program, runs, twelve, min_batch, half, csv, path};

  const bench::Options options = bench::parse_options(7, arguments);

  EXPECT_TRUE(options.runs == 12);
  EXPECT_TRUE(options.warmup == 3);
  EXPECT_TRUE(near(options.min_batch_us, 500.0));
  // Pedir una duracion la fija tambien para las corridas de GPU.
  EXPECT_TRUE(near(options.gpu_min_batch_us, 500.0));
  EXPECT_TRUE(options.csv_path == "out.csv");
  EXPECT_TRUE(!options.quick);
}

void test_parse_extra_options() {
  char program[] = "bench";
  char corpus[] = "--corpus";
  char path[] = "data/otro.txt";
  char runs[] = "--runs";
  char five[] = "5";
  char* arguments[] = {program, corpus, path, runs, five};
  std::string corpus_path = "data/corpus.txt";
  std::string untouched = "igual";

  const bench::Options options =
      bench::parse_options(5,
                           arguments,
                           {{"--corpus", "ARCHIVO", "texto a medir", &corpus_path},
                            {"--otra", "VALOR", "no se pasa", &untouched}});

  EXPECT_TRUE(corpus_path == "data/otro.txt");
  EXPECT_TRUE(untouched == "igual");
  EXPECT_TRUE(options.runs == 5);
  // Sin pedir una duracion, las corridas de GPU duran diez veces las de CPU.
  EXPECT_TRUE(near(options.min_batch_us, 2000.0));
  EXPECT_TRUE(near(options.gpu_min_batch_us, 20000.0));
  EXPECT_TRUE(near(options.gpu_ramp_us, 500000.0));
}

void test_quick_mode_runs_the_minimum() {
  char program[] = "bench";
  char quick[] = "--quick";
  char* arguments[] = {program, quick};
  const bench::Options options = bench::parse_options(2, arguments);
  FakeClock clock{2.0, {}};

  const bench::Stats stats = bench::measure(options, clock);

  EXPECT_TRUE(options.quick);
  EXPECT_TRUE(near(options.gpu_min_batch_us, 0.0));
  EXPECT_TRUE(near(options.gpu_ramp_us, 0.0));
  EXPECT_TRUE(stats.iterations == 1);
  EXPECT_TRUE(stats.runs == 3);
  // 1 de arranque, 1 de calentamiento y 3 medidas, sin calibrar.
  EXPECT_TRUE(clock.batches.size() == 5);
}

void test_csv_row() {
  EXPECT_TRUE(bench::csv_field("RTX 3060 Ti") == "RTX 3060 Ti");
  EXPECT_TRUE(bench::csv_field("a,b") == "\"a,b\"");
  EXPECT_TRUE(bench::csv_field("disco de 12\"") == "\"disco de 12\"\"\"");

  const bench::Stats stats = bench::summarize({1.5, 2.5, 3.5}, 8);
  const std::string row =
      bench::csv_row("launch_overhead", "gpu_kernel", "n=1024", stats, sample_environment());

  EXPECT_TRUE(row ==
              "launch_overhead,gpu_kernel,n=1024,3,8,1.5000,2.0000,2.5000,3.0000,3.5000,"
              "GPU (nvcc),RTX 3060 Ti,12.1,596.49,\"Ryzen 7, 8 nucleos\",16,g++ 10.5.0,Release");
}

void test_report_writes_csv() {
  const std::string path = "bench_harness_test.csv";
  bench::Options options;
  options.csv_path = path;
  const bench::Stats stats = bench::summarize({1.5, 2.5, 3.5}, 8);

  {
    bench::Report report("demo", "una pregunta", options, sample_environment());
    report.add("first", "n=1", stats);
    report.add("second", "n=2", stats);
  }
  const std::vector<std::string> lines = read_lines(path);
  EXPECT_TRUE(lines.size() == 3);
  EXPECT_TRUE(lines.size() == 3 && lines[0] == bench::csv_header());
  EXPECT_TRUE(lines.size() == 3 && lines[1].rfind("demo,first,n=1,", 0) == 0);
  EXPECT_TRUE(lines.size() == 3 && lines[2].rfind("demo,second,n=2,", 0) == 0);

  // Volver a correr un benchmark reemplaza su archivo, no lo alarga.
  {
    bench::Report report("demo", "una pregunta", options, sample_environment());
    report.add("third", "n=3", stats);
  }
  EXPECT_TRUE(read_lines(path).size() == 2);

  std::remove(path.c_str());
}

}

int main() {
  test_summarize();
  test_measure_repeats_short_operations();
  test_measure_does_not_repeat_long_operations();
  test_parse_options();
  test_parse_extra_options();
  test_quick_mode_runs_the_minimum();
  test_csv_row();
  test_report_writes_csv();
  return test::finish("bench_harness_test");
}
