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

#include "subako_nlp/hamlex/builder/field_encoder.h"

#include <cstdint>
#include <string>

#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/hamlex/builder/encoders/fixed_size_inline_string_encoder.h"
#include "subako_nlp/hamlex/builder/encoders/single_byte_encoder.h"
#include "subako_nlp/int_encoding/int_decode.h"

namespace subako_nlp::hamlex {
namespace {

struct OtherChar {
  char value;
};

using OtherCharEncoder = EncoderTypeAlias<SingleByteEncoder<char>, OtherChar>;

using TestFieldsEncoder =
    FieldsEncoder<FieldEncoder</*Id=*/0, SingleByteEncoder<char>>,
                  FieldEncoder</*Id=*/2, FixedSizeInlineStringEncoder>,
                  FieldEncoder</*Id=*/3, OtherCharEncoder>>;

TEST(EntryEncoderTest, Basic) {
  TestFieldsEncoder fields_encoder{SingleByteEncoder<char>{},
                                   FixedSizeInlineStringEncoder{2},
                                   OtherCharEncoder{}};

  std::string out;
  {
    EntryEncoder entry_encoder{&fields_encoder, &out};

    // Encode out-of-order to check that `EntryDecoder` handles the order.
    ABSL_ASSERT_OK(entry_encoder.Encode("ab"));
    ABSL_ASSERT_OK(entry_encoder.Encode(OtherChar{'y'}));
    ABSL_ASSERT_OK(entry_encoder.Encode('x'));
  }

  absl::string_view data = out;
  std::uint32_t mask;
  ASSERT_TRUE(DecodeVarint32(&data, &mask));
  EXPECT_EQ(mask, 0b1101);
  EXPECT_EQ(data, "xaby");
}

TEST(EntryEncoderTest, WithUnsetFields) {
  TestFieldsEncoder fields_encoder{SingleByteEncoder<char>{},
                                   FixedSizeInlineStringEncoder{2},
                                   OtherCharEncoder{}};
  std::string out;
  {
    EntryEncoder entry_encoder{&fields_encoder, &out};
    ABSL_ASSERT_OK(entry_encoder.Encode("ab"));
  }
  absl::string_view data = out;
  std::uint32_t mask;
  ASSERT_TRUE(DecodeVarint32(&data, &mask));
  EXPECT_EQ(mask, 0b100);
  EXPECT_EQ(data, "ab");
}

}  // namespace
}  // namespace subako_nlp::hamlex
