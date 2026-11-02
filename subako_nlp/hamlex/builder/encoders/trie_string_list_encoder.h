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

#ifndef SUBAKO_NLP_HAMLEX_BUILDER_ENCODERS_TRIE_STRING_LIST_ENCODER_H_
#define SUBAKO_NLP_HAMLEX_BUILDER_ENCODERS_TRIE_STRING_LIST_ENCODER_H_

#include <cstddef>
#include <string>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/status_builder.h"
#include "absl/strings/escaping.h"
#include "absl/types/span.h"
#include "gloop/util/status/ret_check.h"
#include "subako_nlp/hamlex/trie.h"
#include "subako_nlp/int_encoding/int_encode.h"

namespace subako_nlp::hamlex {

// Encodes a list of strings as their IDs in a trie.
class TrieStringListEncoder {
 public:
  using value_type = absl::Span<const absl::string_view>;

  explicit TrieStringListEncoder(Trie&& trie) : trie_(std::move(trie)) {}

  absl::Status Encode(absl::Span<const absl::string_view> values,
                      std::string& out) const {
    RET_CHECK(!values.empty());
    return EncodeUint32ArrayWithSentinelBit(
        &out, values.size(),
        [this, &values](std::size_t i) -> absl::StatusOr<std::uint32_t> {
          const absl::string_view value = values[i];
          const std::uint32_t id = trie_[value];
          if (id == Trie::kInvalidId) {
            return absl::StatusBuilder(absl::StatusCode::kInvalidArgument)
                   << "Value not in trie \"" << absl::Utf8SafeCHexEscape(value)
                   << "\"";
          }
          return id;
        });
  }

 private:
  Trie trie_;
};

}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_BUILDER_ENCODERS_TRIE_STRING_LIST_ENCODER_H_
