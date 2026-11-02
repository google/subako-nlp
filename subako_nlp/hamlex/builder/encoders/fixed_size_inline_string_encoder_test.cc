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

#include "subako_nlp/hamlex/builder/encoders/fixed_size_inline_string_encoder.h"

#include <string>

#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/hamlex/decoders/fixed_size_inline_string_decoder.h"

namespace subako_nlp::hamlex {
namespace {

using ::absl_testing::IsOk;
using ::testing::Not;

TEST(FixedSizeInlineStringEncoderTest, BasicTest) {
  FixedSizeInlineStringEncoder encoder{2};
  std::string data_str;
  ABSL_ASSERT_OK(encoder.Encode("ab", data_str));

  absl::string_view data = data_str;
  EXPECT_EQ(FixedSizeInlineStringDecoder{2}.Decode(data), data_str);
}

TEST(FixedSizeInlineStringEncoderTest, InvalidSizeTest) {
  FixedSizeInlineStringEncoder encoder{2};
  std::string data;
  EXPECT_THAT(encoder.Encode("a", data), Not(IsOk()));
}

}  // namespace
}  // namespace subako_nlp::hamlex
