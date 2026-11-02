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

#ifndef SUBAKO_NLP_HAMLEX_DECODERS_VARINT32_WITH_FLAGS_DECODER_H_
#define SUBAKO_NLP_HAMLEX_DECODERS_VARINT32_WITH_FLAGS_DECODER_H_

#include <algorithm>
#include <cstddef>

#include "absl/strings/string_view.h"
#include "subako_nlp/hamlex/decoders/varint32_decoder.h"
#include "subako_nlp/hamlex/uint32_with_flags.h"

namespace subako_nlp::hamlex {

// Decodes a varint32 shifted by N bits as well as the N LSB bits as booleans.
template <size_t N>
class Varint32WithFlagsDecoder {
 public:
  using value_type = UInt32WithFlags<N>;

  value_type Decode(absl::string_view& data) const {
    value_type value;
    value.value = hamlex::Varint32Decoder{}.Decode(data);
    for (int i = 0; i < N; ++i) {
      value.flags[i] = (value.value & 1) == 1;
      value.value >>= 1;
    }
    return value;
  }
};

}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_DECODERS_VARINT32_WITH_FLAGS_DECODER_H_
