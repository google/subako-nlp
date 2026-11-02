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

#ifndef SUBAKO_NLP_HAMLEX_BUILDER_ENCODERS_VARINT32_ENCODER_H_
#define SUBAKO_NLP_HAMLEX_BUILDER_ENCODERS_VARINT32_ENCODER_H_

#include <string>

#include "subako_nlp/int_encoding/int_encode.h"

namespace subako_nlp::hamlex {

// Encodes a single std::uint32_t as a varint32.
class Varint32Encoder {
 public:
  using value_type = std::uint32_t;

  absl::Status Encode(std::uint32_t value, std::string& out) const {
    EncodeVarint32(&out, value);
    return absl::OkStatus();
  }
};

}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_BUILDER_ENCODERS_VARINT32_ENCODER_H_
