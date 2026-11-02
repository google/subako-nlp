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

#include "subako_nlp/hamlex/builder/list_offsets_builder.h"

#include <cstddef>
#include <initializer_list>

#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/hamlex/list_offsets.h"

namespace subako_nlp::hamlex {
namespace {

using ::testing::AllOf;
using ::testing::Eq;
using ::testing::Field;

auto ListOffsetsSpanEq(std::size_t begin, std::size_t size) -> auto {
  return AllOf(Field("begin", &ListOffsets::Span::begin, Eq(begin)),
               Field("size", &ListOffsets::Span::size, Eq(size)));
}

TEST(ListOffsetsBuilderTest, Basic) {
  const auto list_offsets_data = BuildListOffsets({0, 10, 25, 29});

  flatbuffers::FlatBufferBuilder fbb;
  ABSL_ASSERT_OK_AND_ASSIGN(const auto offsets,
                            ListOffsets::From(flatbuffers::GetTemporaryPointer(
                                fbb, list_offsets_data.ToFlatBuffer(fbb))));
  EXPECT_THAT(offsets.Get(0), ListOffsetsSpanEq(0, 10));
  EXPECT_THAT(offsets.Get(1), ListOffsetsSpanEq(10, 15));
  EXPECT_THAT(offsets.Get(2), ListOffsetsSpanEq(25, 4));
}

TEST(ListOffsetsBuilderTest, FromStrings) {
  const auto list_offsets_data = BuildListOffsetsFromStrings(
      std::initializer_list<absl::string_view>{"a", "bc", "de"});

  flatbuffers::FlatBufferBuilder fbb;
  ABSL_ASSERT_OK_AND_ASSIGN(const auto offsets,
                            ListOffsets::From(flatbuffers::GetTemporaryPointer(
                                fbb, list_offsets_data.ToFlatBuffer(fbb))));
  EXPECT_THAT(offsets.Get(0), ListOffsetsSpanEq(0, 1));
  EXPECT_THAT(offsets.Get(1), ListOffsetsSpanEq(1, 2));
  EXPECT_THAT(offsets.Get(2), ListOffsetsSpanEq(3, 2));
}

}  // namespace
}  // namespace subako_nlp::hamlex
