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

#include "subako_nlp/maxent/maxent_feature.h"

#include <string>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"

namespace subako_nlp {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::Eq;
using ::testing::Not;

TEST(MaxEntFeatureTest, ParseMaxEntFeature_SinglePart) {
  EXPECT_THAT(ParseMaxEntFeature("WL1:hello"),
              IsOkAndHolds(Eq(MaxEntFeature{{{"WL1", "hello"}}})));
}

TEST(MaxEntFeatureTest, ParseMaxEntFeature_TwoParts) {
  EXPECT_THAT(
      ParseMaxEntFeature("WL2:hello_WL1:world"),
      IsOkAndHolds(Eq(MaxEntFeature{{{"WL2", "hello"}, {"WL1", "world"}}})));
}

TEST(MaxEntFeatureTest, ParseMaxEntFeature_SinglePartValueWithColon) {
  EXPECT_THAT(ParseMaxEntFeature("WL1::"),
              IsOkAndHolds(Eq(MaxEntFeature{{{"WL1", ":"}}})));
}

TEST(MaxEntFeatureTest, ParseMaxEntFeature_TwoPartValueWithColon) {
  EXPECT_THAT(ParseMaxEntFeature("WL2:a:_WL1::"),
              IsOkAndHolds(Eq(MaxEntFeature{{{"WL2", "a:"}, {"WL1", ":"}}})));
}

TEST(MaxEntFeatureTest, ParseMaxEntFeature_TwoPartValueWithUnderscore) {
  EXPECT_THAT(
      ParseMaxEntFeature("WL2:a_b_WL1:c_d"),
      IsOkAndHolds(Eq(MaxEntFeature{{{"WL2", "a_b"}, {"WL1", "c_d"}}})));
}

TEST(MaxEntFeatureTest,
     ParseMaxEntFeature_TwoPartValueWithColonSecondWithColon) {
  EXPECT_THAT(ParseMaxEntFeature("C:first_WL1::"),
              IsOkAndHolds(Eq(MaxEntFeature{{{"C", "first"}, {"WL1", ":"}}})));
}

TEST(MaxEntFeatureTest, ParseMaxEntFeature_EmptyFeatureIsInvalid) {
  EXPECT_THAT(ParseMaxEntFeature(""),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(MaxEntFeatureTest, ParseMaxEntFeature_MissingValue) {
  EXPECT_THAT(ParseMaxEntFeature("first"),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(MaxEntFeatureTest, ParseMaxEntFeature_MissingType) {
  EXPECT_THAT(ParseMaxEntFeature("first:_:"),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(MaxEntFeatureTest, MaxEntFeature_HashEq) {
  const MaxEntFeatureHasher hash;
  const std::string value_1 = "hello";
  const std::string value_2 = std::string("h") + "ello";
  const auto a = MaxEntFeature{{{"WL1", value_1}}};
  const auto b = MaxEntFeature{{{"WL1", value_2}}};
  EXPECT_THAT(hash(a), Eq(hash(b)));
  EXPECT_THAT(hash(a), Not(Eq(hash(MaxEntFeature{{{"WL1", "world"}}}))));
}

}  // namespace
}  // namespace subako_nlp
