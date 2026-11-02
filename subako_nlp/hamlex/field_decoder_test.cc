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

#include "subako_nlp/hamlex/field_decoder.h"

#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/hamlex/decoders/fixed_size_inline_string_decoder.h"
#include "subako_nlp/hamlex/decoders/single_byte_decoder.h"

namespace subako_nlp::hamlex {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::testing::Not;

struct OtherString {
  absl::string_view value;

  bool operator==(const OtherString& other) const {
    return value == other.value;
  }
  [[maybe_unused]] bool operator!=(const OtherString& other) const {
    return value != other.value;
  }
};

using OtherStringDecoder =
    DecoderTypeAlias<FixedSizeInlineStringDecoder, OtherString>;

using TestFieldsDecoder =
    FieldsDecoder<FieldDecoder</*Id=*/1, SingleByteDecoder<char>>,
                  FieldDecoder</*Id=*/3, FixedSizeInlineStringDecoder>,
                  FieldDecoder</*Id=*/5, OtherStringDecoder>>;

TEST(FieldsDecoderTest, BasicTest) {
  TestFieldsDecoder decoder{SingleByteDecoder<char>{},
                            FixedSizeInlineStringDecoder{/*len=*/2},
                            OtherStringDecoder{/*len=*/1}};
  absl::string_view data{"abcd"};
  EXPECT_THAT(decoder.Decode(1, data),
              IsOkAndHolds(TestFieldsDecoder::value_type{'a'}));
  EXPECT_THAT(decoder.Decode(3, data),
              IsOkAndHolds(TestFieldsDecoder::value_type{"bc"}));
  EXPECT_THAT(decoder.Decode(5, data),
              IsOkAndHolds(TestFieldsDecoder::value_type{OtherString{"d"}}));
  EXPECT_THAT(decoder.Decode(7, data), Not(IsOk()));
}

}  // namespace
}  // namespace subako_nlp::hamlex
