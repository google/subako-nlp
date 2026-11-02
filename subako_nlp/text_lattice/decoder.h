// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef SUBAKO_NLP_TEXT_LATTICE_DECODER_H_
#define SUBAKO_NLP_TEXT_LATTICE_DECODER_H_

#include <cstddef>
#include <vector>

#include "subako_nlp/text_lattice/text_lattice.h"

namespace subako_nlp {

// Finds the best path in a lattice.
template <typename LatticeT>
class TextLatticeDecoderInterface {
 public:
  virtual ~TextLatticeDecoderInterface() = default;

  virtual std::vector<typename LatticeT::value_type*> Decode(
      const LatticeT& lattice) const = 0;

  virtual std::vector<std::vector<typename LatticeT::value_type*>> NBest(
      const LatticeT& lattice, std::size_t nbest_size) const = 0;
};

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_TEXT_LATTICE_DECODER_H_
