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

#include "subako_nlp/hamlex/builder/fields_mask_encoder.h"

#include <cstdint>
#include <string>

#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "subako_nlp/hamlex/field_id.h"
#include "subako_nlp/hamlex/fields_mask.h"
#include "subako_nlp/int_encoding/int_decode.h"

namespace subako_nlp::hamlex {
namespace {

TEST(FieldMaskEncoderTest, BasicTest) {
  FieldsMaskEncoder encoder;
  EXPECT_FALSE(encoder.IsSet(1));
  encoder.Set(1);
  EXPECT_TRUE(encoder.IsSet(1));
  encoder.Set(3);
  std::string data_str;
  encoder.Encode(data_str);

  std::uint32_t decoded_value;
  {
    absl::string_view data = data_str;
    ASSERT_TRUE(DecodeVarint32(&data, &decoded_value));
  }

  FieldsMask decoded{decoded_value};
  EXPECT_EQ(decoded.CurrentId(), 1);
  EXPECT_EQ(decoded.NextId(), 3);
  EXPECT_EQ(decoded.NextId(), kInvalidFieldId);
}

}  // namespace
}  // namespace subako_nlp::hamlex
