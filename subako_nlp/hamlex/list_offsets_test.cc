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

#include "subako_nlp/hamlex/list_offsets.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "flatbuffers/vector.h"
#include "gloop/util/coding/elias_fano/coding.h"
#include "gloop/util/coding/elias_fano/options.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/hamlex/builder/list_offsets_builder.h"

namespace subako_nlp::hamlex {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;

TEST(ListOffsetsTest, ValidFromAndValidate) {
  const auto built = BuildListOffsets({0, 4, 10, 15});
  flatbuffers::FlatBufferBuilder fbb;
  const auto vec_offset = built.ToFlatBuffer(fbb);
  const auto* vec = flatbuffers::GetTemporaryPointer(fbb, vec_offset);

  EXPECT_THAT(ListOffsets::Validate(vec), IsOk());
  ABSL_ASSERT_OK_AND_ASSIGN(const ListOffsets offsets, ListOffsets::From(vec));
  EXPECT_EQ(offsets.size(), 4u);
  EXPECT_EQ(offsets.max_value(), 15u);
  EXPECT_EQ(offsets.Get(0).begin, 0u);
  EXPECT_EQ(offsets.Get(0).size, 4u);
  EXPECT_EQ(offsets.Get(2).begin, 10u);
  EXPECT_EQ(offsets.Get(2).size, 5u);
}

TEST(ListOffsetsTest, RejectsNullAndInvalidHeadersInFrom) {
  EXPECT_THAT(ListOffsets::From(nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ListOffsets::Validate(nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ListOffsets::From(absl::string_view("")),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Unsupported Elias-Fano version.
  std::string v1(64, '\0');
  v1[0] = 1;
  EXPECT_THAT(ListOffsets::From(v1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ListOffsets::Validate(v1),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Empty Elias-Fano array (size == 0 violates element count + 1 invariant).
  {
    const auto empty_built = BuildListOffsets({});
    flatbuffers::FlatBufferBuilder empty_fbb;
    const auto empty_vec_offset = empty_built.ToFlatBuffer(empty_fbb);
    const auto* empty_vec =
        flatbuffers::GetTemporaryPointer(empty_fbb, empty_vec_offset);
    EXPECT_THAT(ListOffsets::From(empty_vec),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(ListOffsets::Validate(empty_vec),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // Truncated valid buffer.
  std::vector<std::uint64_t> values;
  values.reserve(100);
  for (std::uint64_t i = 0; i < 100; ++i) {
    values.push_back(i * 7);
  }
  const auto built = BuildListOffsets(values);
  flatbuffers::FlatBufferBuilder fbb;
  const auto vec_offset = built.ToFlatBuffer(fbb);
  const auto* vec = flatbuffers::GetTemporaryPointer(fbb, vec_offset);
  const absl::string_view raw(reinterpret_cast<const char*>(vec->data()),
                              vec->size());
  ASSERT_GT(raw.size(), 8u);
  EXPECT_THAT(ListOffsets::From(raw.substr(0, raw.size() - 1)),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ListOffsetsTest, ValidateRejectsCorruptedPayload) {
  std::vector<std::uint64_t> values;
  values.reserve(400);
  for (std::uint64_t i = 0; i < 400; ++i) {
    values.push_back(i * 5);
  }
  const auto built = BuildListOffsets(values);
  flatbuffers::FlatBufferBuilder fbb;
  const auto vec_offset = built.ToFlatBuffer(fbb);
  const auto* vec = flatbuffers::GetTemporaryPointer(fbb, vec_offset);
  std::string corrupted(reinterpret_cast<const char*>(vec->data()),
                        vec->size());
  // Flip high bits after the header to break bit-count / dense-index
  // invariants while keeping the header and buffer length valid.
  for (std::size_t i = 10; i < corrupted.size(); ++i) {
    corrupted[i] = '\0';
  }
  EXPECT_THAT(ListOffsets::From(corrupted), IsOk());
  EXPECT_THAT(ListOffsets::Validate(corrupted),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ListOffsetsTest, RequiresOnesIndexAboveMaxBitsNoIndex) {
  auto encode = [](elias_fano::Options::Index index, int count) {
    elias_fano::Encoder2 encoder(index);
    for (int i = 0; i < count; ++i) {
      EXPECT_TRUE(encoder.Append(static_cast<std::uint64_t>(i) * 7));
    }
    return encoder.FinalizeToStr();
  };

  ABSL_ASSERT_OK_AND_ASSIGN(const std::string small_none,
                            encode(elias_fano::Options::NONE, 3));
  ABSL_ASSERT_OK_AND_ASSIGN(
      const elias_fano::Options small_opts,
      elias_fano::Options::Decode(absl::MakeSpan(small_none)));
  ASSERT_LE(small_opts.bits(), elias_fano::Options::kMaxBitsNoIndex);
  EXPECT_THAT(ListOffsets::From(small_none), IsOk());
  EXPECT_THAT(ListOffsets::Validate(small_none), IsOk());

  for (const elias_fano::Options::Index index :
       {elias_fano::Options::NONE, elias_fano::Options::ZEROS}) {
    ABSL_ASSERT_OK_AND_ASSIGN(const std::string missing_ones,
                              encode(index, 100));
    ABSL_ASSERT_OK_AND_ASSIGN(
        const elias_fano::Options opts,
        elias_fano::Options::Decode(absl::MakeSpan(missing_ones)));
    ASSERT_GT(opts.bits(), elias_fano::Options::kMaxBitsNoIndex);
    EXPECT_THAT(ListOffsets::From(missing_ones),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(ListOffsets::Validate(missing_ones),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  ABSL_ASSERT_OK_AND_ASSIGN(const std::string with_ones,
                            encode(elias_fano::Options::ONES, 100));
  EXPECT_THAT(ListOffsets::From(with_ones), IsOk());
  EXPECT_THAT(ListOffsets::Validate(with_ones), IsOk());
}

TEST(ListOffsetsTest, GetHandlesBlockBoundariesLargeGapsAndOutOfRange) {
  std::vector<std::uint64_t> values;
  values.reserve(300);
  values.push_back(0);
  for (std::uint64_t i = 1; i < 300; ++i) {
    values.push_back(1000000 + i * 3);
  }
  const auto built = BuildListOffsets(values);
  ABSL_ASSERT_OK_AND_ASSIGN(const ListOffsets offsets,
                            ListOffsets::From(built.data()));
  EXPECT_EQ(offsets.Get(0).begin, 0u);
  EXPECT_EQ(offsets.Get(0).size, 1000003u);
  // kD1 - 1 (255) crosses a dense index block boundary.
  EXPECT_EQ(offsets.Get(254).begin, values[254]);
  EXPECT_EQ(offsets.Get(254).size, 3u);
  EXPECT_EQ(offsets.Get(255).begin, values[255]);
  EXPECT_EQ(offsets.Get(255).size, 3u);
  EXPECT_EQ(offsets.Get(256).begin, values[256]);
  EXPECT_EQ(offsets.Get(256).size, 3u);
  EXPECT_EQ(offsets.Get(299).begin, 0u);
  EXPECT_EQ(offsets.Get(299).size, 0u);
  EXPECT_EQ(offsets.Get(UINT32_MAX).begin, 0u);
  EXPECT_EQ(offsets.Get(UINT32_MAX).size, 0u);
}

}  // namespace
}  // namespace subako_nlp::hamlex
