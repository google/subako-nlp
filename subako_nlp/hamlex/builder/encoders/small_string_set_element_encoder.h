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

#ifndef SUBAKO_NLP_HAMLEX_BUILDER_ENCODERS_SMALL_STRING_SET_ELEMENT_ENCODER_H_
#define SUBAKO_NLP_HAMLEX_BUILDER_ENCODERS_SMALL_STRING_SET_ELEMENT_ENCODER_H_

#include <cstddef>
#include <string>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "gloop/util/status/ret_check.h"
#include "subako_nlp/hamlex/builder/small_string_vector_builder.h"

namespace subako_nlp::hamlex {

// Encodes a small string set element as a single-byte index.
class SmallStringSetElementEncoder {
 public:
  using value_type = absl::string_view;

  // `data` must outlive the encoder.
  static absl::StatusOr<SmallStringSetElementEncoder> From(
      const SmallStringSetData* data) {
    RET_CHECK_LE(data->size(), 256)
        << "Set too large: cannot use single-byte index encoding";
    return SmallStringSetElementEncoder{data};
  }

  SmallStringSetElementEncoder(SmallStringSetElementEncoder&& other) noexcept
      : data_(other.data_) {}

  absl::Status Encode(absl::string_view value, std::string& out) const {
    ABSL_ASSIGN_OR_RETURN(const std::size_t index, data_->Get(value));
    out += static_cast<char>(index);
    return absl::OkStatus();
  }

 private:
  explicit SmallStringSetElementEncoder(const SmallStringSetData* data)
      : data_(data) {}
  const SmallStringSetData* data_;
};

};  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_BUILDER_ENCODERS_SMALL_STRING_SET_ELEMENT_ENCODER_H_
