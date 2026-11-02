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

#ifndef SUBAKO_NLP_HAMLEX_DECODERS_ENTRY_REFERENCE_DECODER_H_
#define SUBAKO_NLP_HAMLEX_DECODERS_ENTRY_REFERENCE_DECODER_H_

#include <cstdint>

#include "absl/strings/string_view.h"
#include "subako_nlp/hamlex/decoders/varint32_decoder.h"
#include "subako_nlp/hamlex/entry_reference.h"

namespace subako_nlp::hamlex {

// Decodes an `EntryReference` encoded as 2 varints.
class EntryReferenceDecoder {
 public:
  using value_type = EntryReference;

  value_type Decode(absl::string_view& data) const {
    const uint32_t spelling_id = hamlex::Varint32Decoder{}.Decode(data);
    const uint32_t entry_index = hamlex::Varint32Decoder{}.Decode(data);
    return {spelling_id, entry_index};
  }
};

}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_DECODERS_ENTRY_REFERENCE_DECODER_H_
