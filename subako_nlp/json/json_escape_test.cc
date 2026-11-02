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

#include "subako_nlp/json/json_escape.h"

#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace subako_nlp {
namespace {

TEST(JsonEscapeTest, PlainAsciiAndEmpty) {
  EXPECT_EQ(JsonEscape(""), "");
  EXPECT_EQ(JsonEscape("hello world 123"), "hello world 123");
}

TEST(JsonEscapeTest, SpecialCharacters) {
  EXPECT_EQ(JsonEscape("a\"b\\c\nd\re\tf"), "a\\\"b\\\\c\\nd\\re\\tf");
}

TEST(JsonEscapeTest, SingleQuotesAndSlashesUnescaped) {
  EXPECT_EQ(JsonEscape("it's a/b"), "it's a/b");
}

TEST(JsonEscapeTest, ControlCharactersAndDel) {
  EXPECT_EQ(JsonEscape(absl::string_view("\x00\x01\x1f\x7f", 4)),
            "\\u0000\\u0001\\u001f\\u007f");
  // Control character followed by hex digits should not escape the hex digits.
  EXPECT_EQ(JsonEscape("\x01"
                       "abcdef09AF"),
            "\\u0001abcdef09AF");
  // \b and \f are control characters < 0x20, escaped as \u0008 and \u000c.
  EXPECT_EQ(JsonEscape("\b\f"), "\\u0008\\u000c");
}

TEST(JsonEscapeTest, Utf8Preserved) {
  EXPECT_EQ(JsonEscape("日本語 & 😊"), "日本語 & 😊");
}

}  // namespace
}  // namespace subako_nlp
