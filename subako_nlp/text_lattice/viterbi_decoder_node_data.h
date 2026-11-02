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

#ifndef SUBAKO_NLP_TEXT_LATTICE_VITERBI_DECODER_NODE_DATA_H_
#define SUBAKO_NLP_TEXT_LATTICE_VITERBI_DECODER_NODE_DATA_H_

#include "subako_nlp/text_lattice/text_lattice_node.h"

namespace subako_nlp {

// The Node data used by ViterbiDecoder.
//
// This is implemented as a mixin template rather than using multiple
// inheritance. Multiple inheritance prevents the compiler from reusing tail
// padding of sibling base classes under standard C++ ABI layout rules. By
// linearizing the inheritance chain (e.g., G2PNode ->
// TextLatticeViterbiDecoderNodeData -> TextLatticeNode), the compiler can pack
// members like `backtrace_score` directly into the parent class's tail padding.
template <typename Base = TextLatticeNode>
struct TextLatticeViterbiDecoderNodeData : public Base {
  using Base::Base;

  float backtrace_score = 0.0f;
  TextLatticeViterbiDecoderNodeData* prev = nullptr;

  void Clear() {
    Base::Clear();
    backtrace_score = 0.0f;
    prev = nullptr;
  }
};

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_TEXT_LATTICE_VITERBI_DECODER_NODE_DATA_H_
