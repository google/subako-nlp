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

#include "subako_nlp/text_matchers/text_matchers.h"

#include "absl/log/check.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/unicode/unicode_string.h"

namespace subako_nlp::text_matchers {
namespace {

class TextMatchersTest : public ::testing::Test {
 protected:
  static const UnicodeString& GetText() {
    static const UnicodeString* const text = []() {
      auto* result = new UnicodeString();
      CHECK_OK(result->Set("a b c"));
      return result;
    }();
    return *text;
  }

  template <typename Matcher>
  MatchResult Before(int focus, const Matcher& matcher) {
    return MatchBefore(GetText(), focus, matcher);
  }

  template <typename Matcher>
  MatchResult Before(const Matcher& matcher) {
    return Before(pos_, matcher);
  }

  template <typename Matcher>
  MatchResult Match(int focus, const Matcher& matcher) {
    return MatchFrom(GetText(), focus, matcher);
  }

  template <typename Matcher>
  MatchResult Match(const Matcher& matcher) {
    return Match(pos_, matcher);
  }

  template <typename Matcher>
  MatchResult After(int focus, const Matcher& matcher) {
    return MatchAfter(GetText(), focus, matcher);
  }

  template <typename Matcher>
  MatchResult After(const Matcher& matcher) {
    return After(pos_, matcher);
  }

  const int pos_ = 2;  // b
};

TEST_F(TextMatchersTest, BeforeNotTest) {
  EXPECT_FALSE(Before(Not(Eq(' '))).ok());
  EXPECT_EQ(Before(Not(Not(Eq(' ')))).pos, pos_ - 1);
}

TEST_F(TextMatchersTest, AfterNotTest) {
  EXPECT_FALSE(After(Not(Eq(' '))).ok());
  EXPECT_EQ(After(Not(Not(Eq(' ')))).pos, pos_ + 1);
}

TEST_F(TextMatchersTest, BeforeEqTest) {
  EXPECT_EQ(Before(Eq(" ")).pos, pos_ - 1);
  EXPECT_EQ(Before(Eq("a ")).pos, pos_ - 2);
  EXPECT_FALSE(Before(Eq("xa ")).ok());
}

TEST_F(TextMatchersTest, AfterEqTest) {
  EXPECT_EQ(After(Eq(" ")).pos, pos_ + 1);
  EXPECT_EQ(After(Eq(" c")).pos, pos_ + 2);
  EXPECT_FALSE(After(Eq(" cd")).ok());
}

TEST_F(TextMatchersTest, BeforeSeqTest) {
  EXPECT_EQ(Before(Seq(Eq("a"), Eq(" "))).pos, pos_ - 2);
}

TEST_F(TextMatchersTest, AfterSeqTest) {
  EXPECT_EQ(After(Seq(Eq(" "), Eq("c"))).pos, pos_ + 2);
  EXPECT_EQ(After(Seq(Not(Eq("x")), Eq("c"))).pos, pos_ + 2);
  EXPECT_EQ(Match(Seq(Not(Eq("xx")), Eq("c"))).pos, pos_ + 3);
  EXPECT_FALSE(Match(Seq(Eq("b"), Eq(" "), Not(Eq("c")))).ok());
}

TEST_F(TextMatchersTest, CodePointIsTest) {
  const auto is_space_cp = [](char32_t c) { return c == U' '; };

  EXPECT_EQ(After(Seq(CodePointIs(is_space_cp))).pos, pos_ + 1);
  EXPECT_EQ(Before(Seq(CodePointIs(is_space_cp))).pos, pos_ - 1);

  const auto is_space_str = [](absl::string_view c) { return c == " "; };
  EXPECT_EQ(After(Seq(CodePointIs(is_space_str))).pos, pos_ + 1);
  EXPECT_EQ(Before(Seq(CodePointIs(is_space_str))).pos, pos_ - 1);

  const auto is_space_pos = [](const UnicodeStringSlice& text, int pos) {
    return text.code_point(pos) == U' ';
  };
  EXPECT_EQ(After(Seq(CodePointIs(is_space_pos))).pos, pos_ + 1);
  EXPECT_EQ(Before(Seq(CodePointIs(is_space_pos))).pos, pos_ - 1);
}

TEST_F(TextMatchersTest, StarTest) {
  EXPECT_EQ(Match(Star(AnyOf(Eq("b"), Eq(" ")))).pos, pos_ + 2);
  EXPECT_EQ(Before(Star(AnyOf(Eq("a"), Eq(" ")))).pos, pos_ - 2);
  EXPECT_EQ(Match(Star(Eq("x"))).pos, pos_);
  EXPECT_EQ(Before(Star(Eq("x"))).pos, pos_);
}

TEST_F(TextMatchersTest, PlusTest) {
  EXPECT_EQ(Match(Plus(AnyOf(Eq("b"), Eq(" ")))).pos, pos_ + 2);
  EXPECT_EQ(Before(Plus(AnyOf(Eq("a"), Eq(" ")))).pos, pos_ - 2);
  EXPECT_EQ(Match(Plus(Eq("x"))).pos, -(pos_ + 1) - 1);
  EXPECT_EQ(Before(Plus(Eq("x"))).pos, -(pos_ - 1) - 1);
}

TEST_F(TextMatchersTest, PeekTest) {
  EXPECT_EQ(Match(Seq(Eq('b'), Peek(Eq(' ')))).pos, pos_ + 1);
  EXPECT_EQ(Match(Seq(Eq('b'), Peek(Eq('z')))).pos, -(pos_ + 1) - 1);
}

TEST(TextMatchersNotTest, BasicTest) {
  UnicodeString text;
  ABSL_ASSERT_OK(text.Set(""));
  EXPECT_EQ(MatchFrom(text, 0, Not(Eq('a'))).pos, 0);

  ABSL_ASSERT_OK(text.Set("a"));
  EXPECT_EQ(MatchFrom(text, 0, Seq(Eq('a'), Not(Eq('a')))).pos, 1);
  EXPECT_EQ(MatchFrom(text, 0, Not(Eq('a'))).pos, -2);
}

TEST(TextMatchersRepeatTest, BasicTest) {
  UnicodeString text;
  ABSL_ASSERT_OK(text.Set("ababab"));
  EXPECT_EQ(MatchFrom(text, 0, Repeat(1, 3, Eq("ab"))).pos, 6);
  EXPECT_EQ(MatchFrom(text, 0, Repeat(1, 2, Eq("ab"))).pos, 4);
  EXPECT_EQ(MatchFrom(text, 0, RepeatN(2, Eq("ab"))).pos, 4);
  EXPECT_EQ(MatchFrom(text, 0, Repeat(1, 4, Eq("ab"))).pos, 6);
  EXPECT_EQ(MatchFrom(text, 0, Repeat(0, 4, Eq("x"))).pos, 0);
  EXPECT_EQ(MatchFrom(text, 0, AtLeast(2, Eq("ab"))).pos, 6);
  EXPECT_EQ(MatchFrom(text, 0, AtLeast(0, Eq("ab"))).pos, 6);

  EXPECT_EQ(MatchFrom(text, 0, Repeat(4, 5, Eq("ab"))).pos, -7);
  EXPECT_EQ(MatchFrom(text, 0, RepeatN(4, Eq("ab"))).pos, -7);
}

}  // namespace
}  // namespace subako_nlp::text_matchers
