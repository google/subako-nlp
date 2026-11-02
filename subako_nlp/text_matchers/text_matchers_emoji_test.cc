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

#include "subako_nlp/text_matchers/text_matchers_emoji.h"

#include "absl/log/check.h"
#include "absl/status/status_matchers.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/text_matchers/text_matchers.h"
#include "subako_nlp/unicode/unicode_string.h"

namespace subako_nlp::text_matchers {
namespace {

MATCHER_P(FullyMatches, input, "") {
  UnicodeString text;
  CHECK_OK(text.Set(input));
  const auto match_result = MatchFrom(text, 0, arg);
  if (!match_result.ok()) {
    *result_listener << "does not match";
    return false;
  }
  if (match_result.next_pos() != text.size()) {
    *result_listener << "does not match fully (" << match_result.next_pos()
                     << " vs " << text.size();
    return false;
  }
  return true;
}

TEST(TextMatchersEmoji, TagSequence) {
  EXPECT_THAT(kMultiCodePointEmoji,
              FullyMatches("🏴󠁧󠁢󠁥󠁮󠁧󠁿"));
}

TEST(TextMatchersEmoji, WithModifier) {
  EXPECT_THAT(kMultiCodePointEmoji, FullyMatches("👱🏻"));
}

TEST(TextMatchersEmoji, Zwj) {
  EXPECT_THAT(kMultiCodePointEmoji, FullyMatches("👱🏻‍♀️"));
}

}  // namespace
}  // namespace subako_nlp::text_matchers
