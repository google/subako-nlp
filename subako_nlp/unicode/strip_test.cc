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

#include "subako_nlp/unicode/strip.h"

#include <string>

#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"

namespace subako_nlp {
namespace {

using ::testing::IsEmpty;

TEST(StripTest, StripLeading) {
  std::string text("':'abc:?!:");
  auto is_quote_or_colon = [](char32_t c) { return c == U'\'' || c == U':'; };
  EXPECT_EQ(StripLeading(text, is_quote_or_colon), "abc:?!:");
}

TEST(StripTest, StripLeadingMultibyte) {
  std::string text("äääöabäöücd");
  auto is_a_or_o_umlaut = [](char32_t c) { return c == U'ä' || c == U'ö'; };
  EXPECT_EQ(StripLeading(text, is_a_or_o_umlaut), "abäöücd");
}

TEST(StripTest, StripLeadingEmpty) {
  std::string text;
  auto is_quote_or_colon = [](char32_t c) { return c == U'\'' || c == U':'; };
  EXPECT_THAT(StripLeading(text, is_quote_or_colon), IsEmpty());
}

TEST(StripTest, StripLeadingNoMatch) {
  std::string text("abc:?!:");
  auto is_quote_or_colon = [](char32_t c) { return c == U'\'' || c == U':'; };
  EXPECT_EQ(StripLeading(text, is_quote_or_colon), "abc:?!:");
}

TEST(StripTest, StripLeadingAllMatch) {
  std::string text("':':':");
  auto is_quote_or_colon = [](char32_t c) { return c == U'\'' || c == U':'; };
  EXPECT_THAT(StripLeading(text, is_quote_or_colon), IsEmpty());
}

TEST(StripTest, StripLeadingWhitespace) {
  EXPECT_EQ(StripLeading("  hello world", [](char32_t c) { return c == U' '; }),
            "hello world");
}

TEST(StripTest, StripTrailing) {
  std::string text("?':'!abc?!");
  auto is_question_or_exclamation = [](char32_t c) {
    return c == U'?' || c == U'!';
  };
  EXPECT_EQ(StripTrailing(text, is_question_or_exclamation), "?':'!abc");
}

TEST(StripTest, StripTrailingMultibyte) {
  std::string text("abäöücdööüüü");
  auto is_o_or_u_umlaut = [](char32_t c) { return c == U'ö' || c == U'ü'; };
  EXPECT_EQ(StripTrailing(text, is_o_or_u_umlaut), "abäöücd");
}

TEST(StripTest, StripTrailingEmpty) {
  auto is_question_or_exclamation = [](char32_t c) {
    return c == U'?' || c == U'!';
  };
  EXPECT_EQ(StripTrailing("", is_question_or_exclamation), "");
  EXPECT_EQ(StripTrailing(absl::string_view(), is_question_or_exclamation), "");
  EXPECT_EQ(StripTrailing(std::string(), is_question_or_exclamation), "");
}

TEST(StripTest, StripTrailingNoMatch) {
  std::string text("?':'!abc");
  auto is_question_or_exclamation = [](char32_t c) {
    return c == U'?' || c == U'!';
  };
  EXPECT_EQ(StripTrailing(text, is_question_or_exclamation), "?':'!abc");
}

TEST(StripTest, StripTrailingAllMatch) {
  std::string text("?!?!?!?!");
  auto is_question_or_exclamation = [](char32_t c) {
    return c == U'?' || c == U'!';
  };
  EXPECT_THAT(StripTrailing(text, is_question_or_exclamation), IsEmpty());
}

TEST(StripTest, StripTrailingWhitespace) {
  EXPECT_EQ(
      StripTrailing("hello world  ", [](char32_t c) { return c == U' '; }),
      "hello world");
}

bool IsUmlaut(char32_t c) { return c == U'ä' || c == U'ö' || c == U'ü'; }

TEST(StripTest, StripLeadingAndTrailing) {
  std::string text("äääöabäöücdööüüü");
  EXPECT_EQ(StripLeadingAndTrailing(text, IsUmlaut), "abäöücd");
}

TEST(StripTest, StripLeadingAndTrailingAscii) {
  std::string text(":::hello:::");
  auto is_colon = [](char32_t c) { return c == U':'; };
  EXPECT_EQ(StripLeadingAndTrailing(text, is_colon), "hello");
}

TEST(StripTest, StripLeadingAndTrailingEmpty) {
  auto is_colon = [](char32_t c) { return c == U':'; };
  EXPECT_EQ(StripLeadingAndTrailing("", is_colon), "");
  EXPECT_EQ(StripLeadingAndTrailing(absl::string_view(), is_colon), "");
  EXPECT_EQ(StripLeadingAndTrailing(std::string(), is_colon), "");
}

TEST(StripTest, EmptyStringArgumentDoesNotInvokePredicate) {
  int calls = 0;
  auto count_calls = [&](char32_t) {
    ++calls;
    return true;
  };

  EXPECT_EQ(StripLeading("", count_calls), "");
  EXPECT_EQ(StripLeading(absl::string_view(), count_calls), "");
  EXPECT_EQ(StripLeading(std::string(), count_calls), "");

  EXPECT_EQ(StripTrailing("", count_calls), "");
  EXPECT_EQ(StripTrailing(absl::string_view(), count_calls), "");
  EXPECT_EQ(StripTrailing(std::string(), count_calls), "");

  EXPECT_EQ(StripLeadingAndTrailing("", count_calls), "");
  EXPECT_EQ(StripLeadingAndTrailing(absl::string_view(), count_calls), "");
  EXPECT_EQ(StripLeadingAndTrailing(std::string(), count_calls), "");

  EXPECT_EQ(calls, 0);
}

TEST(StripTest, StripLeadingAndTrailingAllMatch) {
  std::string text("äääöööüüü");
  EXPECT_THAT(StripLeadingAndTrailing(text, IsUmlaut), IsEmpty());
}

TEST(StripTest, StripLeadingAndTrailingNoMatch) {
  std::string text("hello");
  auto is_colon = [](char32_t c) { return c == U':'; };
  EXPECT_EQ(StripLeadingAndTrailing(text, is_colon), "hello");
}

TEST(StripTest, StripLeadingAndTrailingWhitespace) {
  EXPECT_EQ(StripLeadingAndTrailing("  hello world  ",
                                    [](char32_t c) { return c == U' '; }),
            "hello world");
}

}  // namespace
}  // namespace subako_nlp
