#pragma once

// El tokenizador en la GPU. Aprende los mismos merges y da los mismos tokens que
// el de CPU. Es para textos grandes: cada merge lanza varios kernels, asi que un
// prompt conviene codificarlo en la CPU.

#include <string_view>
#include <vector>

#include "src/tokenizer/bpe.h"

namespace bpe::gpu {

// Como se mantiene la tabla con las veces que aparece cada par.
enum class Counting {
  Recount,  // la borra y vuelve a contar el texto entero en cada merge
  Update,   // cuenta una vez y en cada merge corrige los pares que cambiaron
};

// Como bpe::train.
std::vector<Merge> train(std::string_view text,
                         int merge_count,
                         std::vector<Token>* encoded = nullptr,
                         Counting counting = Counting::Update);

// Como Tokenizer::encode.
std::vector<Token> encode(const Tokenizer& tokenizer, std::string_view text);

// En que se va el tiempo de aprender, en segundos. Espera a la GPU despues de
// cada paso, asi que la suma es mas que lo que tarda train.
struct StepTimes {
  double count = 0.0;
  double select = 0.0;
  double replace = 0.0;
};

StepTimes time_steps(std::string_view text, int merge_count, Counting counting);

}
