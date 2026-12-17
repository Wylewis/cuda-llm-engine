#pragma once

// Lo comun a las pruebas que comparan un motor con PyTorch: los modelos con sus
// reference.json, como se leen y cuanto error se admite.

#include <string>
#include <vector>

#include "json.h"
#include "src/engine/sequence.h"
#include "src/engine/weights.h"

namespace test {

// El enunciado propone alrededor de 1e-3 de error absoluto en FP32. Aqui se
// exige diez veces menos, y ademas un error relativo al mayor logit de 1e-5:
// el motor hace las mismas operaciones que PyTorch y solo cambia el orden de
// las sumas, y lo medido queda cerca de 1e-5 y de 1e-6 (la entrada 5 de la
// bitacora). El limite relativo es el que vale para los modelos con pesos al
// azar, cuyos logits son de decimas.
inline constexpr float ABSOLUTE_TOLERANCE = 1e-4f;
inline constexpr float RELATIVE_TOLERANCE = 1e-5f;

inline const char* const REFERENCE_MODELS[] = {
    "models/tinystories",
    "tests/fixtures/window",
    "tests/fixtures/narrow",
    "tests/fixtures/wide_conv",
};

// Los modelos que se comparan: las carpetas que se le pasan al programa o, sin
// ninguna, los del repositorio. Los grandes no estan en el repositorio: los
// genera tools/export_scale_models.sh.
inline std::vector<std::string> model_directories(int argc, char** argv) {
  std::vector<std::string> directories(argv + 1, argv + argc);
  if (directories.empty()) {
    for (const char* const model : REFERENCE_MODELS) {
      directories.push_back(std::string(REPO_ROOT) + "/" + model);
    }
  }
  return directories;
}

inline std::vector<engine::Token> tokens_of(const Json& list) {
  std::vector<engine::Token> tokens;
  for (const Json& item : list.items) {
    tokens.push_back(static_cast<engine::Token>(item.number));
  }
  return tokens;
}

inline engine::Config config_of(const Json& json) {
  engine::Config config;
  config.vocab_size = static_cast<int>(json.at("vocab_size").number);
  config.d_model = static_cast<int>(json.at("d_model").number);
  config.n_layers = static_cast<int>(json.at("n_layers").number);
  config.n_heads = static_cast<int>(json.at("n_heads").number);
  config.context = static_cast<int>(json.at("context").number);
  config.conv_width = static_cast<int>(json.at("conv_width").number);
  config.window = static_cast<int>(json.at("window").number);
  return config;
}

}
