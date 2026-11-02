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

#include "subako_nlp/unicode/truncate_string.h"

#include <string>

#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace subako_nlp {
namespace {

TEST(TruncateStringTest, HandlesEmptyInput) {
  EXPECT_EQ(TruncateStringWithEllipsis("", 5), "");
}

TEST(TruncateStringTest, HandlesZeroOrNegativeLimit) {
  EXPECT_EQ(TruncateStringWithEllipsis("Hello World", -1), "");
  EXPECT_EQ(TruncateStringWithEllipsis("Hello World", 0), "");
}

TEST(TruncateStringTest, HandlesEmptyInputWithZeroOrNegativeLimit) {
  EXPECT_EQ(TruncateStringWithEllipsis("", -1), "");
  EXPECT_EQ(TruncateStringWithEllipsis("", 0), "");
}

TEST(TruncateStringTest, NoTruncationWhenShorterThanLimit) {
  EXPECT_EQ(TruncateStringWithEllipsis("Hello", 10), "Hello");
}

TEST(TruncateStringTest, NoTruncationWhenEqualToLimit) {
  EXPECT_EQ(TruncateStringWithEllipsis("Hello", 5), "Hello");
}

TEST(TruncateStringTest, TruncatesASCIIStringAndAppendsEllipsis) {
  // Truncated to 5 code points: 4 characters + 1 code point ellipsis ("…")
  EXPECT_EQ(TruncateStringWithEllipsis("Hello World", 5), "Hell…");
}

TEST(TruncateStringTest, TruncatesUnicodeStringAndAppendsEllipsis) {
  // "🌲🌳🌴🍎🍊🍋" contains 6 code points.
  // Truncated to 4 code points: 3 characters + 1 code point ellipsis ("…")
  EXPECT_EQ(TruncateStringWithEllipsis("🌲🌳🌴🍎🍊🍋", 4), "🌲🌳🌴…");
}

TEST(TruncateStringTest, TruncatesMixedASCIIAndUnicode) {
  // "Hello 🌲🌳🌴" has 9 code points.
  // Truncated to 7 code points: 6 characters ("Hello ") + 1 code point
  // ellipsis ("…")
  EXPECT_EQ(TruncateStringWithEllipsis("Hello 🌲🌳🌴", 7), "Hello …");

  // Truncated to 8 code points: 7 characters ("Hello 🌲") + 1 code point
  // ellipsis ("…")
  EXPECT_EQ(TruncateStringWithEllipsis("Hello 🌲🌳🌴", 8), "Hello 🌲…");
}

TEST(TruncateStringTest, HandlesLimitOfOne) {
  // Truncated to 1 code point: 0 characters + 1 code point ellipsis ("…")
  EXPECT_EQ(TruncateStringWithEllipsis("Hello World", 1), "…");
}

}  // namespace
}  // namespace subako_nlp
