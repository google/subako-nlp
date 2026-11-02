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

#ifndef SUBAKO_NLP_HAMLEX_FIELDS_MASK_H_
#define SUBAKO_NLP_HAMLEX_FIELDS_MASK_H_

#include <cstdint>

#include "absl/log/check.h"
#include "absl/numeric/bits.h"
#include "subako_nlp/hamlex/field_id.h"
#include "subako_nlp/int_encoding/int_decode.h"

namespace subako_nlp::hamlex {

// A bitset of field IDs.
class FieldsMask {
 public:
  explicit FieldsMask(std::uint_least32_t value)
      : value_(value), current_id_(CalculateCurrentId()) {}

  FieldsMask() : value_(0), current_id_(kInvalidFieldId) {}

  // Creates an empty FieldsMask (without any fields).
  static FieldsMask Empty() { return FieldsMask{0}; }

  static FieldsMask Decode(absl::string_view& data) {
    std::uint32_t value;
    [[maybe_unused]] const bool varint32_decoded =
        DecodeVarint32(&data, &value);
    DCHECK(varint32_decoded);
    return FieldsMask{value};
  }

  // Whether the `FieldsMask` is empty (does not contain any fields).
  bool empty() const { return value_ == 0; }

  // Whether the `FieldsMask` has the given field ID.
  FieldId HasId(FieldId id) const { return (value_ & (1 << id)) != 0; }

  // Returns the current (smallest) field ID.
  FieldId CurrentId() const { return current_id_; }

  // Updates the current ID to the next ID.
  // Returns the new current ID.
  // Requires: CurrentId() != kInvalidFieldId
  FieldId NextId() {
    value_ &= ~(1 << current_id_);
    current_id_ = CalculateCurrentId();
    return current_id_;
  }

 private:
  FieldId CalculateCurrentId() {
    return value_ == 0 ? kInvalidFieldId : absl::countr_zero(value_);
  }

  std::uint_least32_t value_;
  FieldId current_id_;
};

}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_FIELDS_MASK_H_
