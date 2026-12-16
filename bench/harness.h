#pragma once

// Arnes de benchmarks: repite una operacion, resume los tiempos y los deja en
// una tabla y, si se pide, en un CSV con el entorno en cada fila. Es C++ puro;
// el reloj de GPU esta en bench/gpu_clock.h.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

#ifndef BENCH_BUILD_TYPE
#define BENCH_BUILD_TYPE "desconocido"
#endif

namespace bench {

struct Options {
  int runs = 20;
  int warmup = 3;
  double min_batch_us = 2000.0;
  // La GPU baja su reloj cuando tiene poco trabajo y tarda decimas de segundo
  // de trabajo seguido en volver a subirlo; mientras tanto el mismo kernel mide
  // hasta 9 veces mas (docs/bitacora.md, entrada 11). Por eso antes de medir
  // se la hace trabajar gpu_ramp_us, y sus corridas duran mas que las de CPU.
  double gpu_min_batch_us = 20000.0;
  double gpu_ramp_us = 500000.0;
  bool quick = false;
  std::string csv_path;
};

// Una opcion con valor que entiende un solo benchmark, ademas de las comunes.
struct ExtraOption {
  std::string name;
  std::string placeholder;
  std::string help;
  std::string* value;
};

inline void print_usage(const char* program, const std::vector<ExtraOption>& extras = {}) {
  std::printf("uso: %s [--runs N] [--warmup N] [--min-batch-ms X] [--csv ARCHIVO] [--quick]",
              program);
  for (const ExtraOption& extra : extras) {
    std::printf(" [%s %s]", extra.name.c_str(), extra.placeholder.c_str());
  }
  std::printf(
      "\n"
      "  --runs N           corridas medidas por caso (por defecto 20)\n"
      "  --warmup N         corridas de calentamiento, que se descartan (por defecto 3)\n"
      "  --min-batch-ms X   cada corrida repite la operacion hasta durar X ms (por defecto 2\n"
      "                     en CPU y 20 en GPU)\n"
      "  --csv ARCHIVO      escribe los resultados en ARCHIVO, reemplazando su contenido\n"
      "  --quick            pocas corridas y pocos casos: solo comprueba que el benchmark corre\n");
  for (const ExtraOption& extra : extras) {
    const std::string flag = extra.name + " " + extra.placeholder;
    std::printf("  %-18s %s\n", flag.c_str(), extra.help.c_str());
  }
}

inline Options parse_options(int argc, char** argv, const std::vector<ExtraOption>& extras = {}) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string argument = argv[i];
    const bool has_value = i + 1 < argc;
    if (argument == "--quick") {
      options.quick = true;
    } else if (argument == "--runs" && has_value) {
      options.runs = std::atoi(argv[++i]);
    } else if (argument == "--warmup" && has_value) {
      options.warmup = std::atoi(argv[++i]);
    } else if (argument == "--min-batch-ms" && has_value) {
      options.min_batch_us = 1000.0 * std::atof(argv[++i]);
      options.gpu_min_batch_us = options.min_batch_us;
    } else if (argument == "--csv" && has_value) {
      options.csv_path = argv[++i];
    } else {
      const auto extra = std::find_if(extras.begin(), extras.end(), [&](const ExtraOption& e) {
        return e.name == argument;
      });
      if (extra == extras.end() || !has_value) {
        print_usage(argv[0], extras);
        std::exit(argument == "--help" ? 0 : 2);
      }
      *extra->value = argv[++i];
    }
  }
  if (options.quick) {
    options.runs = 3;
    options.warmup = 1;
    options.min_batch_us = 0.0;
    options.gpu_min_batch_us = 0.0;
    options.gpu_ramp_us = 0.0;
  }
  if (options.runs < 1 || options.warmup < 0) {
    print_usage(argv[0], extras);
    std::exit(2);
  }
  return options;
}

// Tiempos por operacion, en microsegundos. `iterations` es cuantas veces se
// repitio la operacion dentro de cada corrida.
struct Stats {
  int runs = 0;
  long iterations = 0;
  double min_us = 0.0;
  double q1_us = 0.0;
  double median_us = 0.0;
  double q3_us = 0.0;
  double max_us = 0.0;
};

// Cuantil con interpolacion lineal entre vecinos, la definicion por defecto de
// numpy y pandas: los graficos pueden recalcularlo y obtener lo mismo.
inline double quantile(const std::vector<double>& sorted, double q) {
  const double position = q * static_cast<double>(sorted.size() - 1);
  const std::size_t below = static_cast<std::size_t>(position);
  const std::size_t above = std::min(below + 1, sorted.size() - 1);
  const double fraction = position - static_cast<double>(below);
  return sorted[below] + fraction * (sorted[above] - sorted[below]);
}

inline Stats summarize(std::vector<double> samples_us, long iterations) {
  std::sort(samples_us.begin(), samples_us.end());
  Stats stats;
  stats.runs = static_cast<int>(samples_us.size());
  stats.iterations = iterations;
  stats.min_us = samples_us.front();
  stats.q1_us = quantile(samples_us, 0.25);
  stats.median_us = quantile(samples_us, 0.5);
  stats.q3_us = quantile(samples_us, 0.75);
  stats.max_us = samples_us.back();
  return stats;
}

// run_batch(iterations) ejecuta la operacion `iterations` veces y devuelve los
// microsegundos que tardo el lote entero. El reloj va dentro de run_batch
// porque la CPU y la GPU se miden distinto.
template <class RunBatch>
Stats measure(const Options& options, RunBatch&& run_batch) {
  constexpr long MAX_ITERATIONS = 1L << 30;

  // La primera llamada paga costos que no son de la operacion (crear el
  // contexto de CUDA, tocar la memoria por primera vez): no sirve para calibrar.
  run_batch(1);

  // Una operacion de pocos microsegundos queda cerca de la resolucion del
  // reloj. Se repite dentro de cada corrida hasta que el lote dure lo bastante.
  long iterations = 1;
  if (options.min_batch_us > 0.0) {
    while (iterations < MAX_ITERATIONS && run_batch(iterations) < options.min_batch_us) {
      iterations *= 2;
    }
  }

  for (int i = 0; i < options.warmup; ++i) {
    run_batch(iterations);
  }

  std::vector<double> samples_us;
  samples_us.reserve(options.runs);
  for (int i = 0; i < options.runs; ++i) {
    samples_us.push_back(run_batch(iterations) / static_cast<double>(iterations));
  }
  return summarize(std::move(samples_us), iterations);
}

template <class Operation>
Stats measure_cpu(const Options& options, Operation&& operation) {
  return measure(options, [&](long iterations) {
    const auto start = std::chrono::steady_clock::now();
    for (long i = 0; i < iterations; ++i) {
      operation();
    }
    const auto elapsed = std::chrono::steady_clock::now() - start;
    return std::chrono::duration<double, std::micro>(elapsed).count();
  });
}

// Lo que el enunciado pide reportar junto a cada tabla. Los campos de GPU los
// completa bench/gpu_clock.h.
struct Environment {
  std::string backend = "CPU";
  std::string device = "-";
  std::string cuda = "-";
  std::string driver = "-";
  std::string cpu;
  unsigned threads = 0;
  std::string compiler;
  std::string build;
};

inline std::string cpu_model() {
#ifdef __APPLE__
  char name[256] = {};
  std::size_t size = sizeof name - 1;
  if (sysctlbyname("machdep.cpu.brand_string", name, &size, nullptr, 0) == 0) {
    return name;
  }
#else
  std::ifstream cpuinfo("/proc/cpuinfo");
  for (std::string line; std::getline(cpuinfo, line);) {
    const std::size_t colon = line.find(':');
    if (line.rfind("model name", 0) == 0 && colon != std::string::npos) {
      return line.substr(line.find_first_not_of(' ', colon + 1));
    }
  }
#endif
  return "desconocido";
}

inline std::string compiler_name() {
#if defined(__clang__)
  return std::string("clang ") + __clang_version__;
#elif defined(__GNUC__)
  return std::string("g++ ") + __VERSION__;
#else
  return "desconocido";
#endif
}

inline Environment host_environment() {
  Environment environment;
  environment.cpu = cpu_model();
  environment.threads = std::thread::hardware_concurrency();
  environment.compiler = compiler_name();
  environment.build = BENCH_BUILD_TYPE;
  return environment;
}

inline std::string csv_field(const std::string& text) {
  if (text.find_first_of(",\"\n") == std::string::npos) {
    return text;
  }
  std::string quoted = "\"";
  for (const char character : text) {
    if (character == '"') {
      quoted += '"';
    }
    quoted += character;
  }
  return quoted + "\"";
}

inline const char* csv_header() {
  return "benchmark,variant,params,runs,iterations,min_us,q1_us,median_us,q3_us,max_us,"
         "backend,device,cuda,driver,cpu,threads,compiler,build";
}

inline std::string csv_row(const std::string& benchmark,
                           const std::string& variant,
                           const std::string& params,
                           const Stats& stats,
                           const Environment& environment) {
  char numbers[256];
  std::snprintf(numbers,
                sizeof numbers,
                "%d,%ld,%.4f,%.4f,%.4f,%.4f,%.4f",
                stats.runs,
                stats.iterations,
                stats.min_us,
                stats.q1_us,
                stats.median_us,
                stats.q3_us,
                stats.max_us);
  std::string row = csv_field(benchmark) + "," + csv_field(variant) + "," + csv_field(params);
  row += std::string(",") + numbers;
  row += "," + csv_field(environment.backend) + "," + csv_field(environment.device);
  row += "," + csv_field(environment.cuda) + "," + csv_field(environment.driver);
  row += "," + csv_field(environment.cpu) + "," + std::to_string(environment.threads);
  row += "," + csv_field(environment.compiler) + "," + csv_field(environment.build);
  return row;
}

// Imprime cada resultado apenas se mide y lo agrega al CSV, para que una
// corrida larga que se corta deje guardado lo que alcanzo a medir.
class Report {
 public:
  Report(std::string benchmark,
         const std::string& question,
         Options options,
         Environment environment)
      : benchmark_(std::move(benchmark)),
        options_(std::move(options)),
        environment_(std::move(environment)) {
    std::printf("benchmark  %s\n", benchmark_.c_str());
    std::printf("pregunta   %s\n", question.c_str());
    std::printf("entorno    %s | %s | CUDA %s | driver %s\n",
                environment_.backend.c_str(),
                environment_.device.c_str(),
                environment_.cuda.c_str(),
                environment_.driver.c_str());
    std::printf("           %s | %u hilos | %s | %s\n",
                environment_.cpu.c_str(),
                environment_.threads,
                environment_.compiler.c_str(),
                environment_.build.c_str());
    std::printf("medicion   mediana de %d corridas tras %d de calentamiento, en microsegundos\n",
                options_.runs,
                options_.warmup);
    if (options_.quick) {
      std::printf(
          "aviso      --quick solo comprueba que el benchmark corre: los tiempos no valen\n");
    }
    std::printf("\n%-18s %-12s %10s %12s %12s %12s %12s %12s\n",
                "variante",
                "parametros",
                "iter",
                "minimo",
                "q1",
                "mediana",
                "q3",
                "maximo");
    if (!options_.csv_path.empty()) {
      write_csv_line(csv_header(), std::ios::trunc);
    }
  }

  void add(const std::string& variant, const std::string& params, const Stats& stats) {
    std::printf("%-18s %-12s %10ld %12.3f %12.3f %12.3f %12.3f %12.3f\n",
                variant.c_str(),
                params.c_str(),
                stats.iterations,
                stats.min_us,
                stats.q1_us,
                stats.median_us,
                stats.q3_us,
                stats.max_us);
    std::fflush(stdout);
    if (!options_.csv_path.empty()) {
      write_csv_line(csv_row(benchmark_, variant, params, stats, environment_), std::ios::app);
    }
  }

 private:
  void write_csv_line(const std::string& line, std::ios::openmode mode) {
    std::ofstream file(options_.csv_path, mode);
    file << line << '\n';
    if (!file) {
      std::fprintf(stderr, "no se pudo escribir en %s\n", options_.csv_path.c_str());
      std::exit(1);
    }
  }

  std::string benchmark_;
  Options options_;
  Environment environment_;
};

}
