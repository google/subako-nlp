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

#include "subako_nlp/unicode/grapheme_clusters.h"

#include <vector>

#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "gloop/util/gtl/unique_array.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"

namespace subako_nlp {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::IsEmpty;

TEST(CountGraphemeClusters, Basic) {
  EXPECT_THAT(CountGraphemeClusters(absl::string_view("เมื่อแรกเริ่ม")),
              IsOkAndHolds(9));
}

TEST(GetGraphemeClusterBoundariesSet, Basic) {
  const absl::string_view text = "เมื่อแรกเริ่ม";
  ABSL_ASSERT_OK_AND_ASSIGN(const gtl::UniqueArray<bool> result,
                            GetGraphemeClusterBoundariesSet(text));
  EXPECT_THAT(absl::MakeSpan(result).first(text.size() + 1),
              ElementsAreArray(
                  {// เ
                   true, false, false,
                   // มื่
                   true, false, false, false, false, false, false, false, false,
                   // อ
                   true, false, false,
                   // แ
                   true, false, false,
                   // ร
                   true, false, false,
                   // ก
                   true, false, false,
                   // เ
                   true, false, false,
                   // ริ่
                   true, false, false, false, false, false, false, false, false,
                   // ม
                   true, false, false,
                   // <length>
                   true}));
}

TEST(SplitGraphemeClusters, Basic) {
  EXPECT_THAT(SplitGraphemeClusters(absl::string_view("hello")),
              IsOkAndHolds(ElementsAre("h", "e", "l", "l", "o")));
}

TEST(SplitGraphemeClusters, ThaiText) {
  EXPECT_THAT(
      SplitGraphemeClusters(absl::string_view("เมื่อแรกเริ่ม")),
      IsOkAndHolds(ElementsAre("เ", "มื่", "อ", "แ", "ร", "ก", "เ", "ริ่", "ม")));
}

TEST(SplitGraphemeClusters, Empty) {
  EXPECT_THAT(SplitGraphemeClusters(absl::string_view("")),
              IsOkAndHolds(IsEmpty()));
}

TEST(GetGraphemeClusterBoundariesSetFromSpan, Basic) {
  const absl::string_view text = "เมื่อแรกเริ่ม";
  const std::vector<absl::string_view> clusters = {"เ", "มื่", "อ", "แ", "ร",
                                                   "ก", "เ", "ริ่", "ม"};
  ABSL_ASSERT_OK_AND_ASSIGN(const gtl::UniqueArray<bool> result,
                            GetGraphemeClusterBoundariesSet(text, clusters));
  EXPECT_THAT(absl::MakeSpan(result).first(text.size() + 1),
              ElementsAreArray(
                  {// เ
                   true, false, false,
                   // มื่
                   true, false, false, false, false, false, false, false, false,
                   // อ
                   true, false, false,
                   // แ
                   true, false, false,
                   // ร
                   true, false, false,
                   // ก
                   true, false, false,
                   // เ
                   true, false, false,
                   // ริ่
                   true, false, false, false, false, false, false, false, false,
                   // ม
                   true, false, false,
                   // <length>
                   true}));
}

}  // namespace
}  // namespace subako_nlp
