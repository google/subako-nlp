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

#include "subako_nlp/unicode/re2_tracked_rewrite.h"

#include <memory>
#include <string>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "re2/re2.h"
#include "subako_nlp/unicode/icu_edits.h"
#include "unicode/edits.h"

namespace subako_nlp {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;
using ::testing::Ne;

TEST(Re2TrackedRewriteTest, CompileContextRegexpValidation) {
  // Empty all
  EXPECT_THAT(CompileContextRegexp("", "", ""),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Capturing groups in left_context not allowed
  EXPECT_THAT(CompileContextRegexp("(left)", "match", ""),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Capturing groups are not allowed")));

  // Capturing groups in right_context not allowed
  EXPECT_THAT(CompileContextRegexp("", "match", "(right)"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Capturing groups are not allowed")));

  // Invalid regex
  EXPECT_THAT(CompileContextRegexp("", "[a-", ""),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Match starting with '?' not allowed
  EXPECT_THAT(CompileContextRegexp("", "?:foo", ""),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("cannot start with '?'")));
  EXPECT_THAT(CompileContextRegexp("", "?i:foo", ""),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("cannot start with '?'")));

  // Valid compilation
  auto matcher = CompileContextRegexp("\\s", "a+", "\\s");
  ASSERT_THAT(matcher, IsOk());
  EXPECT_THAT(*matcher, Ne(nullptr));
}

TEST(Re2TrackedRewriteTest, AppendWithBackrefsBasic) {
  std::string out = "prefix_";
  absl::string_view matches[] = {"full_match", "group1", "group2"};
  EXPECT_THAT(AppendWithBackrefs("start \\0 middle \\1 end \\2", matches, out),
              IsOk());
  EXPECT_EQ(out, "prefix_start full_match middle group1 end group2");
}

TEST(Re2TrackedRewriteTest, AppendWithBackrefsEscapedBackslash) {
  std::string out;
  absl::string_view matches[] = {"match", "val"};
  EXPECT_THAT(AppendWithBackrefs("dir\\\\\\1", matches, out), IsOk());
  EXPECT_EQ(out, "dir\\val");
}

TEST(Re2TrackedRewriteTest, AppendWithBackrefsUnmatchedOptionalGroup) {
  std::string out;
  // Group 1 has nullptr data (unmatched optional group)
  absl::string_view matches[] = {"match", absl::string_view()};
  EXPECT_THAT(AppendWithBackrefs("val=[\\1]", matches, out), IsOk());
  EXPECT_EQ(out, "val=[]");
}

TEST(Re2TrackedRewriteTest, AppendWithBackrefsErrorCasesRestoreOut) {
  std::string out = "initial";
  absl::string_view matches[] = {"match", "g1"};

  // Out-of-bounds group index \2 (matches size is 2, valid groups are \0, \1)
  EXPECT_THAT(AppendWithBackrefs("foo \\2", matches, out),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("requests group \\2")));
  EXPECT_EQ(out, "initial");

  // Trailing backslash
  EXPECT_THAT(AppendWithBackrefs("foo\\", matches, out),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("not allowed at end")));
  EXPECT_EQ(out, "initial");

  // Invalid escape character
  EXPECT_THAT(AppendWithBackrefs("foo\\a", matches, out),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must be followed by a digit or '\\'")));
  EXPECT_EQ(out, "initial");
}

TEST(Re2TrackedRewriteTest, AppendWithBackrefsGroup1EditsOptimization) {
  absl::string_view text = "[target]";
  absl::string_view matches[] = {text, text.substr(1, 6)};
  std::string out;
  icu::Edits edits;
  EXPECT_THAT(AppendWithBackrefs("\\1", matches, out, &edits), IsOk());
  EXPECT_EQ(out, "target");
  // [ is deleted (-1), target is unchanged (=6), ] is deleted (-1)
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: -1 =6 -1}");
}

TEST(Re2TrackedRewriteTest, SimpleRewriteWithoutEdits) {
  auto matcher = CompileContextRegexp("", "a", "");
  ASSERT_THAT(matcher, IsOk());

  std::string text = "xaz";
  EXPECT_THAT(RewriteInContext(
                  **matcher,
                  [](absl::Span<const absl::string_view> matches,
                     std::string& out, icu::Edits* edits) {
                    EXPECT_EQ(matches[0], "a");
                    out.append("y");
                    return true;
                  },
                  text),
              IsOk());
  EXPECT_EQ(text, "xyz");
}

TEST(Re2TrackedRewriteTest, SimpleRewriteWithEdits) {
  auto matcher = CompileContextRegexp("", "a", "");
  ASSERT_THAT(matcher, IsOk());

  std::string text = "xaz";
  icu::Edits edits;
  edits.addUnchanged(text.size());
  EXPECT_THAT(RewriteInContext(
                  **matcher,
                  [](absl::Span<const absl::string_view> matches,
                     std::string& out, icu::Edits* edits) {
                    out.append("y");
                    if (edits != nullptr) {
                      edits->addReplace(matches[0].size(), 1);
                    }
                    return true;
                  },
                  text, &edits),
              IsOk());
  EXPECT_EQ(text, "xyz");

  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: =1 1->1 =1}");
}

TEST(Re2TrackedRewriteTest, RewriteWithContext) {
  auto matcher = CompileContextRegexp("x", "a", "z");
  ASSERT_THAT(matcher, IsOk());

  std::string text = "xaz";
  icu::Edits edits;
  edits.addUnchanged(text.size());
  EXPECT_THAT(RewriteInContext(
                  **matcher,
                  [](absl::Span<const absl::string_view> matches,
                     std::string& out, icu::Edits* edits) {
                    out.append("y");
                    if (edits != nullptr) {
                      edits->addReplace(matches[0].size(), 1);
                    }
                    return true;
                  },
                  text, &edits),
              IsOk());
  EXPECT_EQ(text, "xyz");
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: =1 1->1 =1}");
}

TEST(Re2TrackedRewriteTest, OverlappingContexts) {
  // Pattern: "xaxax" -> "xyxyx" when replacing "a" surrounded by "x"
  auto matcher = CompileContextRegexp("x", "a", "x");
  ASSERT_THAT(matcher, IsOk());

  std::string text = "xaxax";
  icu::Edits edits;
  edits.addUnchanged(text.size());
  EXPECT_THAT(RewriteInContext(
                  **matcher,
                  [](absl::Span<const absl::string_view> matches,
                     std::string& out, icu::Edits* edits) {
                    out.append("y");
                    if (edits != nullptr) {
                      edits->addReplace(matches[0].size(), 1);
                    }
                    return true;
                  },
                  text, &edits),
              IsOk());
  EXPECT_EQ(text, "xyxyx");
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: =1 1->1 =1 1->1 =1}");
}

TEST(Re2TrackedRewriteTest, OverlappingLeftContextsConsumed) {
  auto matcher = CompileContextRegexp("xx", "", "");
  ASSERT_THAT(matcher, IsOk());

  std::string text = "xxxxx";
  icu::Edits edits;
  edits.addUnchanged(text.size());
  EXPECT_THAT(RewriteInContext(
                  **matcher,
                  [](absl::Span<const absl::string_view> matches,
                     std::string& out, icu::Edits* edits) {
                    out.append("y");
                    if (edits != nullptr) {
                      edits->addReplace(matches[0].size(), 1);
                    }
                    return true;
                  },
                  text, &edits),
              IsOk());
  EXPECT_EQ(text, "xxyxxyx");
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: =2 +1 =2 +1 =1}");
}

TEST(Re2TrackedRewriteTest, ReplacerReturnsFalseSkipsReplacement) {
  auto matcher = CompileContextRegexp("", "[0-9]+", "");
  ASSERT_THAT(matcher, IsOk());

  std::string text = "item 123 and 456";
  icu::Edits edits;
  edits.addUnchanged(text.size());
  EXPECT_THAT(
      RewriteInContext(
          **matcher,
          [](absl::Span<const absl::string_view> matches, std::string& out,
             icu::Edits* edits) -> absl::StatusOr<bool> {
            if (matches[0] == "123") {
              out.append("ONE");
              if (edits != nullptr) {
                edits->addReplace(matches[0].size(), 3);
              }
              return true;
            }
            return false;  // 456 is skipped
          },
          text, &edits),
      IsOk());
  EXPECT_EQ(text, "item ONE and 456");
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: =5 3->3 =8}");
}

TEST(Re2TrackedRewriteTest, PartialOutputDiscardedWhenReplacerReturnsFalse) {
  auto matcher = CompileContextRegexp("x", "abc", "z");
  ASSERT_THAT(matcher, IsOk());

  std::string text = "xabcz";
  icu::Edits edits;
  edits.addUnchanged(text.size());

  EXPECT_THAT(
      RewriteInContext(
          **matcher,
          [](absl::Span<const absl::string_view> matches, std::string& out,
             icu::Edits* edits) -> absl::StatusOr<bool> {
            out.append("DISCARDED");
            return false;
          },
          text, &edits),
      IsOk());
  EXPECT_EQ(text, "xabcz");
  EXPECT_FALSE(edits.hasChanges());
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: =5}");
}

TEST(Re2TrackedRewriteTest, ReplacerReturnsErrorStopsRewriteAndReturnsStatus) {
  auto matcher = CompileContextRegexp("", "a", "");
  ASSERT_THAT(matcher, IsOk());

  std::string text = "xaz";
  icu::Edits edits;
  edits.addUnchanged(text.size());
  EXPECT_THAT(
      RewriteInContext(
          **matcher,
          [](absl::Span<const absl::string_view> matches, std::string& out,
             icu::Edits* edits) -> absl::StatusOr<bool> {
            return absl::InternalError("custom replacer failure");
          },
          text, &edits),
      StatusIs(absl::StatusCode::kInternal, "custom replacer failure"));
  EXPECT_EQ(text, "xaz");
  EXPECT_FALSE(edits.hasChanges());
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: =3}");
}

TEST(Re2TrackedRewriteTest, BackreferenceExpansion) {
  // match: (\w+)\s+(\w+) -> \2 \1
  auto matcher = CompileContextRegexp("", "(\\w+)\\s+(\\w+)", "");
  ASSERT_THAT(matcher, IsOk());

  std::string text = "hello world";
  icu::Edits edits;
  edits.addUnchanged(text.size());
  EXPECT_THAT(
      RewriteInContext(
          **matcher,
          [](absl::Span<const absl::string_view> matches, std::string& out,
             icu::Edits* edits) -> absl::StatusOr<bool> {
            ABSL_RETURN_IF_ERROR(
                AppendWithBackrefs("\\2 \\1", matches, out, edits));
            return true;
          },
          text, &edits),
      IsOk());
  EXPECT_EQ(text, "world hello");
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: 11->11}");
}

TEST(Re2TrackedRewriteTest, Group1OptimizationWithFineEdits) {
  // match: \[(\w+)\] -> \1
  auto matcher = CompileContextRegexp("", "\\[(\\w+)\\]", "");
  ASSERT_THAT(matcher, IsOk());

  std::string text = "before [target] after";
  icu::Edits edits;
  edits.addUnchanged(text.size());
  EXPECT_THAT(
      RewriteInContext(
          **matcher,
          [](absl::Span<const absl::string_view> matches, std::string& out,
             icu::Edits* edits) -> absl::StatusOr<bool> {
            ABSL_RETURN_IF_ERROR(
                AppendWithBackrefs("\\1", matches, out, edits));
            return true;
          },
          text, &edits),
      IsOk());
  EXPECT_EQ(text, "before target after");
  // [ is deleted (-1), target is unchanged (=6), ] is deleted (-1)
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: =7 -1 =6 -1 =6}");
}

TEST(Re2TrackedRewriteTest, ChainedRewritesComposingEdits) {
  auto rule1 = CompileContextRegexp("", "world", "");
  ASSERT_THAT(rule1, IsOk());

  auto rule2 = CompileContextRegexp("", "hello", "");
  ASSERT_THAT(rule2, IsOk());

  std::string text = "hello world";
  icu::Edits edits;
  edits.addUnchanged(text.size());

  // First rewrite: "hello world" -> "hello earth"
  ASSERT_THAT(RewriteInContext(
                  **rule1,
                  [](absl::Span<const absl::string_view> matches,
                     std::string& out, icu::Edits* edits) {
                    out.append("earth");
                    if (edits != nullptr) {
                      edits->addReplace(matches[0].size(), 5);
                    }
                    return true;
                  },
                  text, &edits),
              IsOk());
  EXPECT_EQ(text, "hello earth");
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: =6 5->5}");

  // Second rewrite: "hello earth" -> "hi earth"
  ASSERT_THAT(RewriteInContext(
                  **rule2,
                  [](absl::Span<const absl::string_view> matches,
                     std::string& out, icu::Edits* edits) {
                    out.append("hi");
                    if (edits != nullptr) {
                      edits->addReplace(matches[0].size(), 2);
                    }
                    return true;
                  },
                  text, &edits),
              IsOk());
  EXPECT_EQ(text, "hi earth");

  // Composed edits should map original "hello world" to "hi earth"
  // "hello" (5) -> "hi" (2), " " (1) unchanged, "world" (5) -> "earth" (5)
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: 5->2 =1 5->5}");
}

TEST(Re2TrackedRewriteTest, NoMatchLeavesEditsAndTextUnmodified) {
  auto matcher = CompileContextRegexp("", "not_present", "");
  ASSERT_THAT(matcher, IsOk());

  std::string text = "hello";
  icu::Edits edits;
  edits.addUnchanged(text.size());

  ASSERT_THAT(RewriteInContext(
                  **matcher,
                  [](absl::Span<const absl::string_view> matches,
                     std::string& out, icu::Edits* edits) {
                    out.append("replaced");
                    return true;
                  },
                  text, &edits),
              IsOk());
  EXPECT_EQ(text, "hello");
  EXPECT_FALSE(edits.hasChanges());
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: =5}");
}

TEST(Re2TrackedRewriteTest, UnicodeMultiByteCharacters) {
  // Russian text: "привет мир" (each Cyrillic character is 2 bytes in UTF-8)
  auto matcher = CompileContextRegexp("", "мир", "");
  ASSERT_THAT(matcher, IsOk());

  std::string text = "привет мир";
  icu::Edits edits;
  edits.addUnchanged(text.size());
  ASSERT_THAT(RewriteInContext(
                  **matcher,
                  [](absl::Span<const absl::string_view> matches,
                     std::string& out, icu::Edits* edits) {
                    out.append("вселенная");
                    if (edits != nullptr) {
                      edits->addReplace(matches[0].size(),
                                        std::string_view("вселенная").size());
                    }
                    return true;
                  },
                  text, &edits),
              IsOk());
  EXPECT_EQ(text, "привет вселенная");
  // "привет " is 12 bytes + 1 space = 13 bytes
  // "мир" is 6 bytes -> "вселенная" is 18 bytes
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: =13 6->18}");
}

TEST(Re2TrackedRewriteTest, UninitializedEditsReturnsError) {
  auto matcher = CompileContextRegexp("", "a", "");
  ASSERT_THAT(matcher, IsOk());

  std::string text = "xaz";
  icu::Edits uninitialized_edits;
  EXPECT_THAT(RewriteInContext(
                  **matcher,
                  [](absl::Span<const absl::string_view> matches,
                     std::string& out, icu::Edits* edits) {
                    out.append("y");
                    if (edits != nullptr) {
                      edits->addReplace(matches[0].size(), 1);
                    }
                    return true;
                  },
                  text, &uninitialized_edits),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Re2TrackedRewriteTest, IdentityReplacementTreatedAsNoChanges) {
  auto matcher = CompileContextRegexp("", "cat", "");
  ASSERT_THAT(matcher, IsOk());

  std::string text = "the cat sat";
  icu::Edits edits;
  edits.addUnchanged(text.size());

  // Replacer replaces "cat" with identical string "cat"
  EXPECT_THAT(RewriteInContext(
                  **matcher,
                  [](absl::Span<const absl::string_view> matches,
                     std::string& out, icu::Edits* edits) {
                    out.append(matches[0]);
                    if (edits != nullptr) {
                      edits->addUnchanged(matches[0].size());
                    }
                    return true;
                  },
                  text, &edits),
              IsOk());
  EXPECT_EQ(text, "the cat sat");
  EXPECT_FALSE(edits.hasChanges());
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: =11}");
}

TEST(Re2TrackedRewriteTest, OverlappingMatchAfterReplacerReturnsFalse) {
  // Matches any 3 lowercase letters.
  auto matcher = CompileContextRegexp("", "[a-z]{3}", "");
  ASSERT_THAT(matcher, IsOk());

  std::string text = "abcdef";
  icu::Edits edits;
  edits.addUnchanged(text.size());

  // First match is "abc" at index 0 (rejected). Advancing by 1 code point
  // allows finding "bcd" at index 1 (which overlaps with "abc").
  EXPECT_THAT(
      RewriteInContext(
          **matcher,
          [](absl::Span<const absl::string_view> matches, std::string& out,
             icu::Edits* edits) -> absl::StatusOr<bool> {
            if (matches[0] == "abc") {
              return false;
            }
            if (matches[0] == "bcd") {
              out.append("XYZ");
              if (edits != nullptr) {
                edits->addReplace(matches[0].size(), 3);
              }
              return true;
            }
            return false;
          },
          text, &edits),
      IsOk());
  EXPECT_EQ(text, "aXYZef");
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: =1 3->3 =2}");
}

TEST(Re2TrackedRewriteTest, OptionalCapturingGroupInMatch) {
  auto matcher = CompileContextRegexp("", "(a)?b", "");
  ASSERT_THAT(matcher, IsOk());

  std::string text = "b";
  icu::Edits edits;
  edits.addUnchanged(text.size());

  EXPECT_THAT(RewriteInContext(
                  **matcher,
                  [](absl::Span<const absl::string_view> matches,
                     std::string& out, icu::Edits* edits) {
                    EXPECT_EQ(matches[0], "b");
                    EXPECT_TRUE(matches[1].empty());
                    out.append("X");
                    if (edits != nullptr) {
                      edits->addReplace(matches[0].size(), 1);
                    }
                    return true;
                  },
                  text, &edits),
              IsOk());
  EXPECT_EQ(text, "X");
  EXPECT_EQ(EditsDebugString(edits), "{icu::Edits: 1->1}");
}

TEST(Re2TrackedRewriteTest, NoCapturingGroupsReturnsError) {
  RE2 regexp("abc");
  ASSERT_TRUE(regexp.ok());
  ASSERT_EQ(regexp.NumberOfCapturingGroups(), 0);

  std::string text = "abc";
  EXPECT_THAT(RewriteInContext(
                  regexp,
                  [](absl::Span<const absl::string_view> matches,
                     std::string& out, icu::Edits* edits) {
                    out.append("X");
                    return true;
                  },
                  text),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("at least one capturing group")));
}

}  // namespace
}  // namespace subako_nlp
