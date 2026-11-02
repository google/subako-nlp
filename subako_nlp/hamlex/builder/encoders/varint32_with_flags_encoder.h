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

#ifndef SUBAKO_NLP_HAMLEX_BUILDER_ENCODERS_VARINT32_WITH_FLAGS_ENCODER_H_
#define SUBAKO_NLP_HAMLEX_BUILDER_ENCODERS_VARINT32_WITH_FLAGS_ENCODER_H_

#include <cstddef>
#include <iterator>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/strings/str_format.h"
#include "subako_nlp/hamlex/uint32_with_flags.h"
#include "subako_nlp/int_encoding/int_encode.h"

namespace subako_nlp::hamlex {

// Encodes a single std::uint32_t as a varint32 shifted by n-bits and a
// number of n following booleans as the n LSB in the varint. i-th boolean
// is encoded on the i-th bit.
template <size_t N>
class Varint32WithFlagsEncoder {
 public:
  using value_type = UInt32WithFlags<N>;

  absl::Status Encode(const UInt32WithFlags<N>& value, std::string& out) const {
    std::uint32_t shifted_value = value.value;
    for (size_t i = N; i-- > 0;) {
      shifted_value <<= 1;
      shifted_value |= value.flags[i] ? 1 : 0;
    }
    EncodeVarint32(&out, shifted_value);
    return absl::OkStatus();
  }
};
}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_BUILDER_ENCODERS_VARINT32_WITH_FLAGS_ENCODER_H_
