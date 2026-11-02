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

#include "subako_nlp/hamlex/fields_mask.h"

#include "absl/status/status_matchers.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "subako_nlp/hamlex/field_id.h"

namespace subako_nlp::hamlex {
namespace {

TEST(FieldsMaskTest, BasicTest) {
  FieldsMask mask{0b1100101};
  EXPECT_TRUE(mask.HasId(0));
  EXPECT_FALSE(mask.HasId(1));
  EXPECT_TRUE(mask.HasId(2));
  EXPECT_FALSE(mask.HasId(3));
  EXPECT_FALSE(mask.HasId(4));
  EXPECT_TRUE(mask.HasId(5));
  EXPECT_TRUE(mask.HasId(6));
  EXPECT_FALSE(mask.HasId(7));

  EXPECT_EQ(mask.CurrentId(), 0);
  EXPECT_EQ(mask.NextId(), 2);
  EXPECT_EQ(mask.NextId(), 5);
  EXPECT_EQ(mask.NextId(), 6);
  EXPECT_EQ(mask.NextId(), kInvalidFieldId);
}

TEST(FieldsMaskTest, EmptyTrueTest) {
  EXPECT_TRUE(FieldsMask::Empty().empty());
}

TEST(FieldsMaskTest, EmptyFalseTest) { EXPECT_FALSE(FieldsMask{1}.empty()); }

}  // namespace
}  // namespace subako_nlp::hamlex
