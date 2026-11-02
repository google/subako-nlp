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

#include "subako_nlp/unicode/normalize_prose_whitespace.h"

#include <string>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/unicode/icu_edits.h"
#include "unicode/edits.h"

namespace subako_nlp {
namespace {

using ::absl_testing::StatusIs;
using ::testing::Eq;

TEST(NormalizeProseWhitespaceTest, AsciiWhitespace) {
  std::string text = "a b  c";
  icu::Edits edits;
  edits.addUnchanged(text.size());
  ABSL_EXPECT_OK(NormalizeProseWhitespace(text, &edits));
  EXPECT_THAT(text, Eq("a b c"));
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: =3 2->1 =1}");
}

TEST(NormalizeProseWhitespaceTest, TrimWhitespace) {
  std::string text = "  a b ";
  icu::Edits edits;
  edits.addUnchanged(text.size());
  ABSL_EXPECT_OK(NormalizeProseWhitespace(text, &edits));
  EXPECT_THAT(text, Eq(" a b "));
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: 2->1 =4}");
}

TEST(NormalizeProseWhitespaceTest, OnlyWhitespace) {
  std::string text = "  ";
  icu::Edits edits;
  edits.addUnchanged(text.size());
  ABSL_EXPECT_OK(NormalizeProseWhitespace(text, &edits));
  EXPECT_THAT(text, Eq(" "));
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: 2->1}");
}

TEST(NormalizeProseWhitespaceTest, EmptyString) {
  std::string text = "";
  icu::Edits edits;
  ABSL_EXPECT_OK(NormalizeProseWhitespace(text, &edits));
  EXPECT_THAT(text, Eq(""));
  EXPECT_FALSE(edits.hasChanges());
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits:}");
}

TEST(NormalizeProseWhitespaceTest, NonAsciiWhitespace) {
  std::string text = "a\u00A0\u205Fb\u2009c";
  icu::Edits edits;
  edits.addUnchanged(text.size());
  // \u00A0: No-Break Space
  // \u205F: Medium Mathematical Space
  // \u2009: Thin Space
  ABSL_EXPECT_OK(NormalizeProseWhitespace(text, &edits));
  EXPECT_THAT(text, Eq("a b c"));
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: =1 5->1 =1 3->1 =1}");
}

TEST(NormalizeProseWhitespaceTest, IdeographicSpace) {
  std::string text = "hello\u3000world";
  icu::Edits edits;
  edits.addUnchanged(text.size());
  // \u3000: Ideographic space (fullwidth space, 3 bytes in UTF-8)
  ABSL_EXPECT_OK(NormalizeProseWhitespace(text, &edits));
  EXPECT_THAT(text, Eq("hello world"));
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: =5 3->1 =5}");
}

TEST(NormalizeProseWhitespaceTest,
     SingleNewlinePreservedWhenAtEndOfWhitespace) {
  std::string text = "hello \nworld";
  icu::Edits edits;
  edits.addUnchanged(text.size());
  ABSL_EXPECT_OK(NormalizeProseWhitespace(text, &edits));
  EXPECT_THAT(text, Eq("hello\nworld"));
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: =5 2->1 =5}");
}

TEST(NormalizeProseWhitespaceTest,
     SingleNewlinePreservedWhenSurroundedBySpaces) {
  std::string text = "hello \n world";
  icu::Edits edits;
  edits.addUnchanged(text.size());
  ABSL_EXPECT_OK(NormalizeProseWhitespace(text, &edits));
  EXPECT_THAT(text, Eq("hello\nworld"));
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: =5 3->1 =5}");
}

TEST(NormalizeProseWhitespaceTest, SingleNewlinePreservedWhenFollowedBySpace) {
  std::string text = "hello\n world";
  icu::Edits edits;
  edits.addUnchanged(text.size());
  ABSL_EXPECT_OK(NormalizeProseWhitespace(text, &edits));
  EXPECT_THAT(text, Eq("hello\nworld"));
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: =5 2->1 =5}");
}

TEST(NormalizeProseWhitespaceTest,
     DoubleNewlinePreservedWhenAtEndOfWhitespace) {
  std::string text = "para1  \n\npara2";
  icu::Edits edits;
  edits.addUnchanged(text.size());
  ABSL_EXPECT_OK(NormalizeProseWhitespace(text, &edits));
  EXPECT_THAT(text, Eq("para1\n\npara2"));
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: =5 4->2 =5}");
}

TEST(NormalizeProseWhitespaceTest,
     MultipleNewlinesSeparatedBySpacesCollapsedToDouble) {
  std::string text = "para1 \n \n para2";
  icu::Edits edits;
  edits.addUnchanged(text.size());
  ABSL_EXPECT_OK(NormalizeProseWhitespace(text, &edits));
  EXPECT_THAT(text, Eq("para1\n\npara2"));
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: =5 5->2 =5}");
}

TEST(NormalizeProseWhitespaceTest, TripleNewlineCollapsedToDouble) {
  std::string text = "para1\n\n\npara2";
  icu::Edits edits;
  edits.addUnchanged(text.size());
  ABSL_EXPECT_OK(NormalizeProseWhitespace(text, &edits));
  EXPECT_THAT(text, Eq("para1\n\npara2"));
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: =5 3->2 =5}");
}

TEST(NormalizeProseWhitespaceTest, TrailingNewlinePreserved) {
  std::string text = "text\n";
  icu::Edits edits;
  edits.addUnchanged(text.size());
  ABSL_EXPECT_OK(NormalizeProseWhitespace(text, &edits));
  EXPECT_THAT(text, Eq("text\n"));
  EXPECT_FALSE(edits.hasChanges());
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: =5}");
}

TEST(NormalizeProseWhitespaceTest, TrailingDoubleNewlinePreserved) {
  std::string text = "text\n\n";
  icu::Edits edits;
  edits.addUnchanged(text.size());
  ABSL_EXPECT_OK(NormalizeProseWhitespace(text, &edits));
  EXPECT_THAT(text, Eq("text\n\n"));
  EXPECT_FALSE(edits.hasChanges());
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: =6}");
}

TEST(NormalizeProseWhitespaceTest, TrailingWhitespaceAfterNewlineCollapsed) {
  std::string text = "text\n  ";
  icu::Edits edits;
  edits.addUnchanged(text.size());
  ABSL_EXPECT_OK(NormalizeProseWhitespace(text, &edits));
  EXPECT_THAT(text, Eq("text\n"));
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: =4 3->1}");
}

TEST(NormalizeProseWhitespaceTest, TrailingWhitespaceBeforeNewlineCollapsed) {
  std::string text = "text  \n";
  icu::Edits edits;
  edits.addUnchanged(text.size());
  ABSL_EXPECT_OK(NormalizeProseWhitespace(text, &edits));
  EXPECT_THAT(text, Eq("text\n"));
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: =4 3->1}");
}

TEST(NormalizeProseWhitespaceTest,
     TrailingWhitespaceSurroundingDoubleNewlineCollapsed) {
  std::string text = "text  \n\n  ";
  icu::Edits edits;
  edits.addUnchanged(text.size());
  ABSL_EXPECT_OK(NormalizeProseWhitespace(text, &edits));
  EXPECT_THAT(text, Eq("text\n\n"));
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: =4 6->2}");
}

TEST(NormalizeProseWhitespaceTest, NullEditsPointer) {
  std::string text = "hello   world";
  ABSL_EXPECT_OK(NormalizeProseWhitespace(text, nullptr));
  EXPECT_THAT(text, Eq("hello world"));
}

TEST(NormalizeProseWhitespaceTest, InvalidUtf8ReturnsError) {
  std::string invalid1 = "\xFF";
  EXPECT_THAT(NormalizeProseWhitespace(invalid1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  std::string invalid2 = "valid \x80 invalid";
  EXPECT_THAT(NormalizeProseWhitespace(invalid2),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(NormalizeProseWhitespaceTest, UninitializedEditsReturnsError) {
  std::string text = "hello   world";
  icu::Edits uninitialized_edits;
  EXPECT_THAT(NormalizeProseWhitespace(text, &uninitialized_edits),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(NormalizeProseWhitespaceTest, ComposesWithPreExistingEdits) {
  // Simulate an earlier step changing "greetings" (9 bytes) -> "hi" (2 bytes).
  // Initial string: "greetings   world" (17 bytes).
  // Intermediate text: "hi   world" (10 bytes).
  // Step 1 edits: 9->2 =8 (maps original 17 bytes to intermediate 10 bytes).
  icu::Edits edits;
  edits.addReplace(9, 2);
  edits.addUnchanged(8);

  std::string text = "hi   world";
  ABSL_EXPECT_OK(NormalizeProseWhitespace(text, &edits));
  EXPECT_THAT(text, Eq("hi world"));
  // Step 2 edits on "hi   world": =2 3->1 =5.
  // Composed edits from original "greetings   world" (17 bytes) to "hi world"
  // (8 bytes): "greetings" (9) -> "hi" (2) "   " (3) -> " " (1) "world" (5)
  // unchanged (=5)
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: 9->2 3->1 =5}");
}

TEST(NormalizeProseWhitespaceTest, NoChangesPreservesPreExistingEdits) {
  // Simulate an earlier step replacing "hello" (5) -> "hi" (2).
  // Initial string: "hello world" (11 bytes).
  // Intermediate text: "hi world" (8 bytes).
  // Step 1 edits: 5->2 =6.
  icu::Edits edits;
  edits.addReplace(5, 2);
  edits.addUnchanged(6);

  std::string text = "hi world";
  ABSL_EXPECT_OK(NormalizeProseWhitespace(text, &edits));
  EXPECT_THAT(text, Eq("hi world"));
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: 5->2 =6}");
}

TEST(NormalizeProseWhitespaceTest, RemoveLeadingWhitespace) {
  std::string text = "  hello  world  ";
  icu::Edits edits;
  edits.addUnchanged(text.size());
  ABSL_EXPECT_OK(NormalizeProseWhitespace(
      NormalizeProseWhitespaceOptions{.remove_leading = true}, text, &edits));
  EXPECT_THAT(text, Eq("hello world "));
  // "  " (-2), "hello" (=5), "  " (2->1), "world" (=5), "  " (2->1)
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: -2 =5 2->1 =5 2->1}");
}

TEST(NormalizeProseWhitespaceTest, RemoveTrailingWhitespace) {
  std::string text = "  hello  world  ";
  icu::Edits edits;
  edits.addUnchanged(text.size());
  ABSL_EXPECT_OK(NormalizeProseWhitespace(
      NormalizeProseWhitespaceOptions{.remove_trailing = true}, text, &edits));
  EXPECT_THAT(text, Eq(" hello world"));
  // "  " (2->1), "hello" (=5), "  " (2->1), "world" (=5), "  " (-2)
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: 2->1 =5 2->1 =5 -2}");
}

TEST(NormalizeProseWhitespaceTest, RemoveLeadingAndTrailingWhitespace) {
  std::string text = "  hello  world  ";
  icu::Edits edits;
  edits.addUnchanged(text.size());
  ABSL_EXPECT_OK(NormalizeProseWhitespace(
      NormalizeProseWhitespaceOptions{.remove_leading = true,
                                      .remove_trailing = true},
      text, &edits));
  EXPECT_THAT(text, Eq("hello world"));
  // "  " (-2), "hello" (=5), "  " (2->1), "world" (=5), "  " (-2)
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: -2 =5 2->1 =5 -2}");
}

TEST(NormalizeProseWhitespaceTest, RemoveLeadingAndTrailingWithNewlines) {
  std::string text = "\n\nhello\nworld\n\n";
  icu::Edits edits;
  edits.addUnchanged(text.size());
  ABSL_EXPECT_OK(NormalizeProseWhitespace(
      NormalizeProseWhitespaceOptions{.remove_leading = true,
                                      .remove_trailing = true},
      text, &edits));
  EXPECT_THAT(text, Eq("hello\nworld"));
  // "\n\n" (-2), "hello\nworld" (=11), "\n\n" (-2)
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: -2 =11 -2}");
}

TEST(NormalizeProseWhitespaceTest,
     WhitespaceOnlyStringWithRemoveLeadingOrTrailing) {
  {
    std::string text = "   ";
    ABSL_EXPECT_OK(NormalizeProseWhitespace(
        NormalizeProseWhitespaceOptions{.remove_leading = true}, text));
    EXPECT_THAT(text, Eq(""));
  }
  {
    std::string text = "   ";
    ABSL_EXPECT_OK(NormalizeProseWhitespace(
        NormalizeProseWhitespaceOptions{.remove_trailing = true}, text));
    EXPECT_THAT(text, Eq(""));
  }
  {
    std::string text = "   ";
    ABSL_EXPECT_OK(NormalizeProseWhitespace(
        NormalizeProseWhitespaceOptions{.remove_leading = true,
                                        .remove_trailing = true},
        text));
    EXPECT_THAT(text, Eq(""));
  }
}

TEST(NormalizeProseWhitespaceTest, CustomIsWhitespace) {
  std::string text = "a_b__c";
  icu::Edits edits;
  edits.addUnchanged(text.size());
  ABSL_EXPECT_OK(NormalizeProseWhitespace(
      {.is_whitespace = [](char32_t c) -> bool { return c == '_'; }}, text,
      &edits));
  EXPECT_THAT(text, Eq("a b c"));
}

TEST(NormalizeProseWhitespaceTest, DefaultIsWhitespace) {
  EXPECT_TRUE(CodePointHasWhiteSpaceProperty(' '));
  EXPECT_TRUE(CodePointHasWhiteSpaceProperty('\t'));
  EXPECT_TRUE(CodePointHasWhiteSpaceProperty('\n'));
  EXPECT_TRUE(CodePointHasWhiteSpaceProperty(0x3000));  // Ideographic space
  EXPECT_FALSE(CodePointHasWhiteSpaceProperty('a'));
}

}  // namespace
}  // namespace subako_nlp
