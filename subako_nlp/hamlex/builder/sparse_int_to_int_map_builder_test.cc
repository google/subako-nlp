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

#include "subako_nlp/hamlex/builder/sparse_int_to_int_map_builder.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/types/span.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "gloop/util/coding/elias_fano/coding.h"
#include "gloop/util/coding/elias_fano/options.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/hamlex/decoders/shrunk_array.lite.fbs.h"
#include "subako_nlp/hamlex/sparse_int_to_int_map.h"
#include "subako_nlp/hamlex/sparse_int_to_int_map.lite.fbs.h"

namespace subako_nlp::hamlex {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::Eq;
using ::testing::Optional;

TEST(SparseIntToIntMapTest, Basic) {
  const SparseIntToIntMapBuilderResult result = BuildSparseIntToIntMap(
      std::vector<std::pair<uint64_t, uint64_t>>{{3, 30}, {5, 50}, {1, 10}});

  flatbuffers::FlatBufferBuilder fbb;
  const auto* fb =
      flatbuffers::GetTemporaryPointer(fbb, result.ToFlatBuffer(fbb));
  EXPECT_THAT(SparseIntToIntMap::Validate(fb), IsOk());
  ABSL_ASSERT_OK_AND_ASSIGN(const auto map, SparseIntToIntMap::From(fb));
  EXPECT_EQ(map[0], std::nullopt);
  EXPECT_THAT(map[1], Optional(Eq(10)));
  EXPECT_EQ(map[2], std::nullopt);
  EXPECT_THAT(map[3], Optional(Eq(30)));
  EXPECT_EQ(map[4], std::nullopt);
  EXPECT_THAT(map[5], Optional(Eq(50)));
  EXPECT_EQ(map[6], std::nullopt);
  EXPECT_EQ(map.size(), 3);
}

TEST(SparseIntToIntMapTest, Empty) {
  const SparseIntToIntMapBuilderResult result =
      BuildSparseIntToIntMapFromSorted({});

  flatbuffers::FlatBufferBuilder fbb;
  const auto* fb =
      flatbuffers::GetTemporaryPointer(fbb, result.ToFlatBuffer(fbb));
  EXPECT_THAT(SparseIntToIntMap::Validate(fb), IsOk());
  ABSL_ASSERT_OK_AND_ASSIGN(const auto map, SparseIntToIntMap::From(fb));
  EXPECT_EQ(map[0], std::nullopt);
  EXPECT_EQ(map[1], std::nullopt);
  EXPECT_EQ(map.size(), 0);
}

TEST(SparseIntToIntMapTest, RejectsInvalidInputs) {
  EXPECT_THAT(SparseIntToIntMap::From(nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(SparseIntToIntMap::Validate(nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Missing keys.
  {
    flatbuffers::FlatBufferBuilder fbb;
    const auto* fb =
        flatbuffers::GetTemporaryPointer(fbb, CreateSparseIntToIntMapFb(fbb));
    EXPECT_THAT(SparseIntToIntMap::From(fb),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(SparseIntToIntMap::Validate(fb),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Valid keys, missing values.
  {
    const SparseIntToIntMapBuilderResult valid = BuildSparseIntToIntMap(
        std::vector<std::pair<uint64_t, uint64_t>>{{1, 10}});
    flatbuffers::FlatBufferBuilder valid_fbb;
    const auto* valid_fb = flatbuffers::GetTemporaryPointer(
        valid_fbb, valid.ToFlatBuffer(valid_fbb));

    flatbuffers::FlatBufferBuilder bad_fbb;
    const auto keys = bad_fbb.CreateVector(valid_fb->keys()->data(),
                                           valid_fb->keys()->size());
    const auto* bad_fb = flatbuffers::GetTemporaryPointer(
        bad_fbb, CreateSparseIntToIntMapFb(bad_fbb, keys));
    EXPECT_THAT(SparseIntToIntMap::From(bad_fb),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(SparseIntToIntMap::Validate(bad_fb),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Valid keys, malformed ShrunkArray values key.
  {
    const SparseIntToIntMapBuilderResult valid = BuildSparseIntToIntMap(
        std::vector<std::pair<uint64_t, uint64_t>>{{1, 10}});
    flatbuffers::FlatBufferBuilder valid_fbb;
    const auto* valid_fb = flatbuffers::GetTemporaryPointer(
        valid_fbb, valid.ToFlatBuffer(valid_fbb));

    flatbuffers::FlatBufferBuilder bad_fbb;
    const auto keys = bad_fbb.CreateVector(valid_fb->keys()->data(),
                                           valid_fb->keys()->size());
    std::uint8_t bad_key_bytes[16] = {};
    bad_key_bytes[0] = 65;  // main width 3 > 64
    const ShrunkArrayFbKey bad_key(bad_key_bytes);
    const auto arr = bad_fbb.CreateVector(std::vector<std::uint8_t>(8, 0));
    const auto bad_values = CreateShrunkArrayFb(bad_fbb, &bad_key, arr);
    const auto* bad_fb = flatbuffers::GetTemporaryPointer(
        bad_fbb, CreateSparseIntToIntMapFb(bad_fbb, keys, bad_values));
    EXPECT_THAT(SparseIntToIntMap::From(bad_fb),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(SparseIntToIntMap::Validate(bad_fb),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Valid keys, truncated ShrunkArray values buffer caught by Validate().
  {
    std::vector<std::pair<uint64_t, uint64_t>> pairs;
    for (uint64_t i = 0; i < 16; ++i) {
      pairs.emplace_back(i * 3 + 1, (i + 1) * 100);
    }
    const SparseIntToIntMapBuilderResult valid = BuildSparseIntToIntMap(pairs);
    flatbuffers::FlatBufferBuilder valid_fbb;
    const auto* valid_fb = flatbuffers::GetTemporaryPointer(
        valid_fbb, valid.ToFlatBuffer(valid_fbb));
    ASSERT_NE(valid_fb->values(), nullptr);
    ASSERT_NE(valid_fb->values()->array(), nullptr);
    ASSERT_GE(valid_fb->values()->array()->size(), 16);

    flatbuffers::FlatBufferBuilder bad_fbb;
    const auto keys = bad_fbb.CreateVector(valid_fb->keys()->data(),
                                           valid_fb->keys()->size());
    const ShrunkArrayFbKey key = *valid_fb->values()->key();
    const auto truncated =
        bad_fbb.CreateVector(valid_fb->values()->array()->data(),
                             valid_fb->values()->array()->size() - 8);
    const auto bad_values = CreateShrunkArrayFb(bad_fbb, &key, truncated);
    const auto* bad_fb = flatbuffers::GetTemporaryPointer(
        bad_fbb, CreateSparseIntToIntMapFb(bad_fbb, keys, bad_values));
    EXPECT_THAT(SparseIntToIntMap::Validate(bad_fb),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Truncated Elias-Fano keys caught in O(1) by From() and by Validate().
  {
    const SparseIntToIntMapBuilderResult valid = BuildSparseIntToIntMap(
        std::vector<std::pair<uint64_t, uint64_t>>{{1, 10}, {5, 50}});
    flatbuffers::FlatBufferBuilder valid_fbb;
    const auto* valid_fb = flatbuffers::GetTemporaryPointer(
        valid_fbb, valid.ToFlatBuffer(valid_fbb));
    ASSERT_GE(valid_fb->keys()->size(), 6);

    flatbuffers::FlatBufferBuilder bad_fbb;
    const auto truncated_keys =
        bad_fbb.CreateVector(valid_fb->keys()->data(), 5);
    const ShrunkArrayFbKey key = *valid_fb->values()->key();
    const auto arr = bad_fbb.CreateVector(valid_fb->values()->array()->data(),
                                          valid_fb->values()->array()->size());
    const auto values = CreateShrunkArrayFb(bad_fbb, &key, arr);
    const auto* bad_fb = flatbuffers::GetTemporaryPointer(
        bad_fbb, CreateSparseIntToIntMapFb(bad_fbb, truncated_keys, values));
    EXPECT_THAT(SparseIntToIntMap::From(bad_fb),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(SparseIntToIntMap::Validate(bad_fb),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Malformed Elias-Fano header invariants (unsupported version, unknown index
  // flags, or empty array with non-zero max_value/width) caught in O(1) by
  // From().
  for (const std::vector<std::uint8_t>& bad_header :
       std::vector<std::vector<std::uint8_t>>{
           {1, 0, 1, 0, 0},    // unsupported version 1
           {3, 4, 40, 40, 0},  // unknown index flag (bits > kMaxBitsNoIndex)
           {3, 0, 0, 1, 0},    // empty with non-zero max_value
           {3, 0, 0, 0, 1},    // empty with non-zero width
       }) {
    std::vector<std::uint8_t> padded = bad_header;
    padded.resize(64, 0);
    flatbuffers::FlatBufferBuilder bad_fbb;
    const auto keys = bad_fbb.CreateVector(padded);
    const ShrunkArrayFbKey zero_key;
    const auto values = CreateShrunkArrayFb(bad_fbb, &zero_key);
    const auto* bad_fb = flatbuffers::GetTemporaryPointer(
        bad_fbb, CreateSparseIntToIntMapFb(bad_fbb, keys, values));
    EXPECT_THAT(SparseIntToIntMap::From(bad_fb),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_FALSE(SparseIntToIntMap::Validate(bad_fb).ok());
  }
}

TEST(SparseIntToIntMapTest, RequiresZerosIndexAboveMaxBitsNoIndex) {
  auto build_keys = [](elias_fano::Options::Index index, int count) {
    elias_fano::Encoder2 encoder(index);
    for (int i = 0; i < count; ++i) {
      EXPECT_TRUE(encoder.Append(static_cast<std::uint64_t>(i) * 7));
    }
    return encoder.FinalizeToStr();
  };

  for (const elias_fano::Options::Index index :
       {elias_fano::Options::NONE, elias_fano::Options::ONES}) {
    ABSL_ASSERT_OK_AND_ASSIGN(const std::string encoded_keys,
                              build_keys(index, 100));
    ABSL_ASSERT_OK_AND_ASSIGN(
        const elias_fano::Options opts,
        elias_fano::Options::Decode(absl::MakeSpan(encoded_keys)));
    ASSERT_GT(opts.bits(), elias_fano::Options::kMaxBitsNoIndex);

    flatbuffers::FlatBufferBuilder fbb;
    const auto keys = fbb.CreateVector(
        reinterpret_cast<const std::uint8_t*>(encoded_keys.data()),
        encoded_keys.size());
    const ShrunkArrayFbKey zero_key;
    const auto values = CreateShrunkArrayFb(fbb, &zero_key);
    const auto* fb = flatbuffers::GetTemporaryPointer(
        fbb, CreateSparseIntToIntMapFb(fbb, keys, values));
    EXPECT_THAT(SparseIntToIntMap::From(fb),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(SparseIntToIntMap::Validate(fb),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Large key set encoded with ZEROS (and without ONES) succeeds.
  {
    std::vector<std::pair<uint64_t, uint64_t>> pairs;
    for (int i = 0; i < 100; ++i) {
      pairs.emplace_back(static_cast<uint64_t>(i) * 7, i + 1);
    }
    const SparseIntToIntMapBuilderResult valid = BuildSparseIntToIntMap(pairs);
    flatbuffers::FlatBufferBuilder valid_fbb;
    const auto* valid_fb = flatbuffers::GetTemporaryPointer(
        valid_fbb, valid.ToFlatBuffer(valid_fbb));
    ABSL_ASSERT_OK_AND_ASSIGN(const std::string zeros_keys,
                              build_keys(elias_fano::Options::ZEROS, 100));

    flatbuffers::FlatBufferBuilder fbb;
    const auto keys = fbb.CreateVector(
        reinterpret_cast<const std::uint8_t*>(zeros_keys.data()),
        zeros_keys.size());
    const ShrunkArrayFbKey key = *valid_fb->values()->key();
    const auto arr = fbb.CreateVector(valid_fb->values()->array()->data(),
                                      valid_fb->values()->array()->size());
    const auto values = CreateShrunkArrayFb(fbb, &key, arr);
    const auto* fb = flatbuffers::GetTemporaryPointer(
        fbb, CreateSparseIntToIntMapFb(fbb, keys, values));
    EXPECT_THAT(SparseIntToIntMap::From(fb), IsOk());
    EXPECT_THAT(SparseIntToIntMap::Validate(fb), IsOk());
  }
}

}  // namespace
}  // namespace subako_nlp::hamlex
