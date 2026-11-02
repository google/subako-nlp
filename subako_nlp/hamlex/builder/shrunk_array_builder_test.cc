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

#include "subako_nlp/hamlex/builder/shrunk_array_builder.h"

#include <string>
#include <utility>

#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/hamlex/builder/encoders/varint32_encoder.h"
#include "subako_nlp/hamlex/decoders/shrunk_array.lite.fbs.h"
#include "subako_nlp/hamlex/decoders/shrunk_array_element_decoder.h"

namespace subako_nlp::hamlex {
namespace {

using ::testing::IsEmpty;

using ShrunkArrayBuilderTest = testing::TestWithParam<ShrunkArrayComplexity>;

TEST_P(ShrunkArrayBuilderTest, Basic) {
  ShrunkArrayBuilder builder;
  builder.Add(10);
  builder.Add(20);
  builder.Add(30);
  ShrunkArrayBuilderResult result = std::move(builder).Build();

  flatbuffers::FlatBufferBuilder fbb;
  const ShrunkArrayFb* fb = flatbuffers::GetTemporaryPointer(
      fbb, result.ToFlatBuffer(fbb, GetParam()));

  ShrunkArrayElementDecoder decoder{fb};
  EXPECT_EQ(decoder[0], 10);
  EXPECT_EQ(decoder[1], 20);
  EXPECT_EQ(decoder[2], 30);

  std::string encoded_str;
  ABSL_ASSERT_OK(Varint32Encoder{}.Encode(1, encoded_str));

  absl::string_view encoded = encoded_str;
  EXPECT_EQ(decoder.Decode(encoded), 20);
  EXPECT_THAT(encoded, IsEmpty());
}

TEST_P(ShrunkArrayBuilderTest, SingleZero) {
  // The single 0 case is special because it is encoded such a way that the data
  // array is empty.
  flatbuffers::FlatBufferBuilder fbb;
  const ShrunkArrayFb* fb = flatbuffers::GetTemporaryPointer(
      fbb, BuildShrunkArrayFlatBuffer(fbb, {0}, GetParam()));

  ShrunkArrayElementDecoder decoder{fb};
  EXPECT_EQ(decoder[0], 0);
}

INSTANTIATE_TEST_SUITE_P(
    Complexity, ShrunkArrayBuilderTest,
    testing::Values(ShrunkArrayComplexity::kZerosMsb,
                    ShrunkArrayComplexity::kZeroSkewedWithRepeats,
                    ShrunkArrayComplexity::kRepeatsFrequency,
                    ShrunkArrayComplexity::kTryAll));

}  // namespace
}  // namespace subako_nlp::hamlex
