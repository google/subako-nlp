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

#ifndef SUBAKO_NLP_HAMLEX_DECODERS_FIXED_SIZE_INLINE_STRING_DECODER_H_
#define SUBAKO_NLP_HAMLEX_DECODERS_FIXED_SIZE_INLINE_STRING_DECODER_H_

#include <cstddef>

#include "absl/strings/string_view.h"

namespace subako_nlp::hamlex {

class FixedSizeInlineStringDecoder {
 public:
  using value_type = absl::string_view;

  explicit FixedSizeInlineStringDecoder(std::size_t len) : len_(len) {}

  absl::string_view Decode(absl::string_view& data) const {
    const absl::string_view result = data.substr(0, len_);
    data.remove_prefix(len_);
    return result;
  }

 private:
  std::size_t len_;
};

}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_DECODERS_FIXED_SIZE_INLINE_STRING_DECODER_H_
