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

#ifndef SUBAKO_NLP_HAMLEX_BUILDER_FIELDS_MASK_ENCODER_H_
#define SUBAKO_NLP_HAMLEX_BUILDER_FIELDS_MASK_ENCODER_H_

#include <cstdint>
#include <string>

#include "subako_nlp/hamlex/field_id.h"
#include "subako_nlp/int_encoding/int_encode.h"

namespace subako_nlp::hamlex {

class FieldsMaskEncoder {
 public:
  void Set(FieldId id) { value_ |= (1 << id); }

  bool IsSet(FieldId id) const { return (value_ & (1 << id)) != 0; }

  void Encode(std::string& out) const { EncodeVarint32(&out, value_); }

 private:
  std::uint_least32_t value_ = 0;
};

}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_BUILDER_FIELDS_MASK_ENCODER_H_
