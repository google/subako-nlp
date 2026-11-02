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

#include "subako_nlp/hamlex/builder/encoders/varint32_with_flags_encoder.h"

#include <string>

#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/hamlex/decoders/varint32_decoder.h"
#include "subako_nlp/hamlex/decoders/varint32_with_flags_decoder.h"

namespace subako_nlp::hamlex {
namespace {

using ::testing::FieldsAre;

TEST(Varint32WithFlagsEncoderTest, OneFlagTrue) {
  std::string data_str;
  ABSL_ASSERT_OK(Varint32WithFlagsEncoder<1>{}.Encode({12, 0b1}, data_str));

  absl::string_view data = data_str;
  const auto shifted_value = Varint32Decoder{}.Decode(data);
  ASSERT_EQ(shifted_value, 12 << 1 | 1);

  data = data_str;
  EXPECT_THAT(Varint32WithFlagsDecoder<1>{}.Decode(data), FieldsAre(12, 0b1));
}

TEST(Varint32WithFlagsEncoderTest, OneFlagFalse) {
  std::string data_str;
  ABSL_ASSERT_OK(Varint32WithFlagsEncoder<1>{}.Encode({12521, 0b0}, data_str));

  absl::string_view data = data_str;
  const auto shifted_value = Varint32Decoder{}.Decode(data);
  ASSERT_EQ(shifted_value, 12521 << 1);

  data = data_str;
  EXPECT_THAT(Varint32WithFlagsDecoder<1>{}.Decode(data),
              FieldsAre(12521, 0b0));
}

TEST(Varint32WithFlagsEncoderTest, FourFlags) {
  std::string data_str;
  ABSL_ASSERT_OK(
      Varint32WithFlagsEncoder<4>{}.Encode({1300, 0b0111}, data_str));

  absl::string_view data = data_str;
  const auto shifted_value = Varint32Decoder{}.Decode(data);
  ASSERT_EQ(shifted_value, 1300 << 4 | 0b0111);

  data = data_str;
  EXPECT_THAT(Varint32WithFlagsDecoder<4>{}.Decode(data),
              FieldsAre(1300, 0b0111));
}
}  // namespace
}  // namespace subako_nlp::hamlex
