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

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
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

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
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

  EXPECT_THAT(ShrunkArrayElementDecoder::Validate(fb), IsOk());
  EXPECT_THAT(ShrunkArrayElementDecoder::Validate(fb, /*raw_size=*/3), IsOk());
  ABSL_ASSERT_OK_AND_ASSIGN(ShrunkArrayElementDecoder decoder,
                            ShrunkArrayElementDecoder::From(fb));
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

  EXPECT_THAT(ShrunkArrayElementDecoder::Validate(fb), IsOk());
  EXPECT_THAT(ShrunkArrayElementDecoder::Validate(fb, /*raw_size=*/1), IsOk());
  ABSL_ASSERT_OK_AND_ASSIGN(ShrunkArrayElementDecoder decoder,
                            ShrunkArrayElementDecoder::From(fb));
  EXPECT_EQ(decoder[0], 0);
}

TEST(ShrunkArrayElementDecoderTest, RejectsInvalidInputs) {
  EXPECT_THAT(ShrunkArrayElementDecoder::From(nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Missing key.
  {
    flatbuffers::FlatBufferBuilder fbb;
    const ShrunkArrayFb* fb =
        flatbuffers::GetTemporaryPointer(fbb, CreateShrunkArrayFb(fbb));
    EXPECT_THAT(ShrunkArrayElementDecoder::From(fb),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Malformed decode key (main width 3 == 65 > 64).
  {
    flatbuffers::FlatBufferBuilder fbb;
    std::uint8_t bad_key_bytes[16] = {};
    bad_key_bytes[0] = 65;
    const ShrunkArrayFbKey key(bad_key_bytes);
    const auto arr = fbb.CreateVector(std::vector<std::uint8_t>(8, 0));
    const ShrunkArrayFb* fb = flatbuffers::GetTemporaryPointer(
        fbb, CreateShrunkArrayFb(fbb, &key, arr));
    EXPECT_THAT(ShrunkArrayElementDecoder::From(fb),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Non-multiple-of-8 array byte size.
  {
    flatbuffers::FlatBufferBuilder fbb;
    const ShrunkArrayFbKey zero_key;
    const auto arr = fbb.CreateVector(std::vector<std::uint8_t>(7, 0));
    const ShrunkArrayFb* fb = flatbuffers::GetTemporaryPointer(
        fbb, CreateShrunkArrayFb(fbb, &zero_key, arr));
    EXPECT_THAT(ShrunkArrayElementDecoder::From(fb),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Non-zero decode key with null array is rejected in O(1).
  {
    flatbuffers::FlatBufferBuilder fbb;
    std::uint8_t nonzero_key_bytes[16] = {};
    nonzero_key_bytes[0] = 1;
    const ShrunkArrayFbKey key(nonzero_key_bytes);
    const ShrunkArrayFb* fb = flatbuffers::GetTemporaryPointer(
        fbb, CreateShrunkArrayFb(fbb, &key, /*array=*/0));
    EXPECT_THAT(ShrunkArrayElementDecoder::From(fb),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(ShrunkArrayElementDecoder::Validate(fb),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Truncated array for non-zero key when raw_size is supplied.
  {
    flatbuffers::FlatBufferBuilder fbb;
    const auto valid_offset =
        BuildShrunkArrayFlatBuffer(fbb, {10, 20, 30, 40, 50, 60, 70, 80},
                                   ShrunkArrayComplexity::kZerosMsb);
    const ShrunkArrayFb* valid_fb =
        flatbuffers::GetTemporaryPointer(fbb, valid_offset);
    ASSERT_NE(valid_fb->key(), nullptr);
    ASSERT_NE(valid_fb->array(), nullptr);
    ASSERT_GE(valid_fb->array()->size(), 8);

    flatbuffers::FlatBufferBuilder bad_fbb;
    const ShrunkArrayFbKey key = *valid_fb->key();
    const auto truncated = bad_fbb.CreateVector(valid_fb->array()->data(),
                                                valid_fb->array()->size() - 8);
    const ShrunkArrayFb* bad_fb = flatbuffers::GetTemporaryPointer(
        bad_fbb, CreateShrunkArrayFb(bad_fbb, &key, truncated));
    EXPECT_THAT(ShrunkArrayElementDecoder::Validate(bad_fb, /*raw_size=*/8),
                StatusIs(absl::StatusCode::kInvalidArgument));
    // The sized From() validates internally, so it rejects it too.
    EXPECT_THAT(ShrunkArrayElementDecoder::From(bad_fb, /*raw_size=*/8),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(ShrunkArrayElementDecoderTest, SizedFrom) {
  flatbuffers::FlatBufferBuilder fbb;
  const ShrunkArrayFb* fb = flatbuffers::GetTemporaryPointer(
      fbb, BuildShrunkArrayFlatBuffer(fbb, {10, 20, 30},
                                      ShrunkArrayComplexity::kZerosMsb));
  ABSL_ASSERT_OK_AND_ASSIGN(
      ShrunkArrayElementDecoder decoder,
      ShrunkArrayElementDecoder::From(fb, /*raw_size=*/3));
  EXPECT_EQ(decoder.size(), 3);
  EXPECT_EQ(decoder[2], 30);
  ABSL_ASSERT_OK_AND_ASSIGN(
      ShrunkArrayElementDecoder prevalidated,
      ShrunkArrayElementDecoder::FromPrevalidated(fb, /*raw_size=*/3));
  EXPECT_EQ(prevalidated[1], 20);
}

INSTANTIATE_TEST_SUITE_P(
    Complexity, ShrunkArrayBuilderTest,
    testing::Values(ShrunkArrayComplexity::kZerosMsb,
                    ShrunkArrayComplexity::kZeroSkewedWithRepeats,
                    ShrunkArrayComplexity::kRepeatsFrequency,
                    ShrunkArrayComplexity::kTryAll));

}  // namespace
}  // namespace subako_nlp::hamlex
