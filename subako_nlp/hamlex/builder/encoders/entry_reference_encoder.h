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

#ifndef SUBAKO_NLP_HAMLEX_BUILDER_ENCODERS_ENTRY_REFERENCE_ENCODER_H_
#define SUBAKO_NLP_HAMLEX_BUILDER_ENCODERS_ENTRY_REFERENCE_ENCODER_H_

#include <string>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "subako_nlp/hamlex/builder/encoders/varint32_encoder.h"
#include "subako_nlp/hamlex/entry_reference.h"

namespace subako_nlp::hamlex {

// Encodes an `EntryReference` as 2 varints.
class EntryReferenceEncoder {
 public:
  using value_type = EntryReference;

  absl::Status Encode(EntryReference value, std::string& out) const {
    ABSL_RETURN_IF_ERROR(
        hamlex::Varint32Encoder{}.Encode(value.spelling_id, out));
    return hamlex::Varint32Encoder{}.Encode(value.entry_index, out);
  }
};

}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_BUILDER_ENCODERS_ENTRY_REFERENCE_ENCODER_H_
