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
#include <utility>
#include <vector>

#include "absl/status/status_matchers.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/hamlex/sparse_int_to_int_map.h"

namespace subako_nlp::hamlex {
namespace {

using ::testing::Eq;
using ::testing::Optional;

TEST(SparseIntToIntMapTest, Basic) {
  const SparseIntToIntMapBuilderResult result = BuildSparseIntToIntMap(
      std::vector<std::pair<uint64_t, uint64_t>>{{3, 30}, {5, 50}, {1, 10}});

  flatbuffers::FlatBufferBuilder fbb;
  ABSL_ASSERT_OK_AND_ASSIGN(
      const auto map, SparseIntToIntMap::From(flatbuffers::GetTemporaryPointer(
                          fbb, result.ToFlatBuffer(fbb))));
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
  ABSL_ASSERT_OK_AND_ASSIGN(
      const auto map, SparseIntToIntMap::From(flatbuffers::GetTemporaryPointer(
                          fbb, result.ToFlatBuffer(fbb))));
  EXPECT_EQ(map[0], std::nullopt);
  EXPECT_EQ(map[1], std::nullopt);
  EXPECT_EQ(map.size(), 0);
}

}  // namespace
}  // namespace subako_nlp::hamlex
