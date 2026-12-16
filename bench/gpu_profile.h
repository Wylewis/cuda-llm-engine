#pragma once

// En que operaciones se va una pasada del motor de GPU.

#include <map>
#include <string>
#include <utility>
#include <vector>

#include "bench/gpu_clock.h"
#include "bench/harness.h"
#include "src/engine/gpu_engine.h"

namespace bench {

// Por operacion, en el orden en que corren, la suma de todas sus veces en una
// pasada. La ultima, "total", es la pasada entera.
using OpStats = std::vector<std::pair<std::string, Stats>>;

// `work` hace una pasada cualquiera, para que la tarjeta suba su reloj, y
// `sample` hace una marcada y devuelve sus tiempos. Se toman options.runs.
template <class Work, class Sample>
OpStats profile_ops(const Options& options, Work&& work, Sample&& sample) {
  ramp_gpu(options, work);
  std::vector<std::string> order;
  std::map<std::string, std::vector<double>> samples;
  for (int run = -options.warmup; run < options.runs; ++run) {
    std::map<std::string, double> sums;
    for (const engine::OpTime& time : sample()) {
      if (sums.emplace(time.op, 0.0).second && run == 0) {
        order.push_back(time.op);
      }
      sums[time.op] += time.us;
      sums["total"] += time.us;
    }
    if (run >= 0) {
      for (const auto& [op, us] : sums) {
        samples[op].push_back(us);
      }
    }
  }
  order.push_back("total");
  OpStats result;
  for (const std::string& op : order) {
    result.emplace_back(op, summarize(samples.at(op), 1));
  }
  return result;
}

}
