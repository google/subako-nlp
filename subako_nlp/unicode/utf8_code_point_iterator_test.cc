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

#include "subako_nlp/unicode/utf8_code_point_iterator.h"

#include <cstddef>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"

namespace subako_nlp {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::testing::ElementsAre;
using ::testing::Not;
using ::testing::Pair;

static_assert(std::bidirectional_iterator<UnsafeUtf8CodePointIterator>);
static_assert(std::bidirectional_iterator<Utf8CodePointIterator>);

TEST(UnsafeUtf8CodePointIteratorTest, EmptyString) {
  absl::string_view empty = "";
  auto begin = UnsafeUtf8CodePointIterator::Begin(empty);
  auto end = UnsafeUtf8CodePointIterator::End(empty);
  EXPECT_EQ(begin, end);
  EXPECT_TRUE(UnsafeUtf8CodePoints(empty).empty());
  EXPECT_EQ(std::distance(begin, end), 0);
}

TEST(UnsafeUtf8CodePointIteratorTest, AsciiForwardAndBackward) {
  absl::string_view str = "Hello";
  std::vector<char32_t> forward_chars;
  std::vector<absl::string_view> slices;

  for (auto it = UnsafeUtf8CodePointIterator::Begin(str);
       it != UnsafeUtf8CodePointIterator::End(str); ++it) {
    forward_chars.push_back(*it);
    slices.push_back(it.utf8());
    EXPECT_EQ(it.utf8_size(), 1);
  }

  EXPECT_THAT(forward_chars, ElementsAre('H', 'e', 'l', 'l', 'o'));
  EXPECT_THAT(slices, ElementsAre("H", "e", "l", "l", "o"));

  // Backward iteration
  std::vector<char32_t> backward_chars;
  auto it = UnsafeUtf8CodePointIterator::End(str);
  while (it != UnsafeUtf8CodePointIterator::Begin(str)) {
    --it;
    backward_chars.push_back(*it);
  }
  EXPECT_THAT(backward_chars, ElementsAre('o', 'l', 'l', 'e', 'H'));
}

TEST(UnsafeUtf8CodePointIteratorTest, PostIncrementAndDecrement) {
  absl::string_view str = "ABC";
  auto it = UnsafeUtf8CodePointIterator::Begin(str);

  auto it1 = it++;
  EXPECT_EQ(*it1, 'A');
  EXPECT_EQ(*it, 'B');

  auto it2 = it--;
  EXPECT_EQ(*it2, 'B');
  EXPECT_EQ(*it, 'A');
}

TEST(UnsafeUtf8CodePointIteratorTest, MultibyteCharacters) {
  // 1-byte ('A'), 2-byte ('é' U+00E9), 3-byte ('文' U+6587), 4-byte ('😀'
  // U+1F600)
  absl::string_view str = "A\xC3\xA9\xE6\x96\x87\xF0\x9F\x98\x80";
  auto begin = UnsafeUtf8CodePointIterator::Begin(str);
  auto end = UnsafeUtf8CodePointIterator::End(str);

  EXPECT_EQ(std::distance(begin, end), 4);

  auto it = begin;
  EXPECT_EQ(*it, U'A');
  EXPECT_EQ(it.utf8(), "A");
  EXPECT_EQ(it.utf8_size(), 1);

  ++it;
  EXPECT_EQ(*it, 0x00E9);
  EXPECT_EQ(it.utf8(), "\xC3\xA9");
  EXPECT_EQ(it.utf8_size(), 2);

  ++it;
  EXPECT_EQ(*it, 0x6587);
  EXPECT_EQ(it.utf8(), "\xE6\x96\x87");
  EXPECT_EQ(it.utf8_size(), 3);

  ++it;
  EXPECT_EQ(*it, 0x1F600);
  EXPECT_EQ(it.utf8(), "\xF0\x9F\x98\x80");
  EXPECT_EQ(it.utf8_size(), 4);

  ++it;
  EXPECT_EQ(it, end);

  // Retreat step by step
  --it;
  EXPECT_EQ(*it, 0x1F600);
  --it;
  EXPECT_EQ(*it, 0x6587);
  --it;
  EXPECT_EQ(*it, 0x00E9);
  --it;
  EXPECT_EQ(*it, U'A');
  EXPECT_EQ(it, begin);
}

TEST(UnsafeUtf8CodePointIteratorTest, Decode) {
  absl::string_view str = "A\xC3\xA9\xE6\x96\x87\xF0\x9F\x98\x80";
  auto it = UnsafeUtf8CodePointIterator::Begin(str);

  EXPECT_EQ(it.Decode(), (std::pair<char32_t, absl::string_view>(U'A', "A")));
  ++it;
  EXPECT_EQ(it.Decode(),
            (std::pair<char32_t, absl::string_view>(0x00E9, "\xC3\xA9")));
  ++it;
  EXPECT_EQ(it.Decode(),
            (std::pair<char32_t, absl::string_view>(0x6587, "\xE6\x96\x87")));
  ++it;
  EXPECT_EQ(it.Decode(), (std::pair<char32_t, absl::string_view>(
                             0x1F600, "\xF0\x9F\x98\x80")));
}

TEST(UnsafeUtf8CodePointIteratorTest, ReverseIterator) {
  absl::string_view str = "A\xC3\xA9\xE6\x96\x87\xF0\x9F\x98\x80";
  auto range = UnsafeUtf8CodePoints(str);
  std::vector<char32_t> reversed(range.rbegin(), range.rend());
  EXPECT_THAT(reversed, ElementsAre(0x1F600, 0x6587, 0x00E9, U'A'));
}

TEST(UnsafeUtf8CodePointIteratorTest, RangeForLoop) {
  absl::string_view str = "テスト";
  std::vector<char32_t> collected;
  for (char32_t cp : UnsafeUtf8CodePoints(str)) {
    collected.push_back(cp);
  }
  EXPECT_THAT(collected, ElementsAre(U'テ', U'ス', U'ト'));
}

TEST(UnsafeUtf8CodePointIteratorTest, RelationalOperators) {
  absl::string_view str = "ABC";
  auto it0 = UnsafeUtf8CodePointIterator(str, static_cast<std::size_t>(0));
  auto it1 = UnsafeUtf8CodePointIterator(str, static_cast<std::size_t>(1));
  auto it2 = UnsafeUtf8CodePointIterator(str, static_cast<std::size_t>(2));

  EXPECT_TRUE(it0 == it0);
  EXPECT_TRUE(it0 != it1);
  EXPECT_TRUE(it0 < it1);
  EXPECT_TRUE(it0 <= it1);
  EXPECT_TRUE(it0 <= it0);
  EXPECT_TRUE(it1 > it0);
  EXPECT_TRUE(it1 >= it0);
  EXPECT_TRUE(it1 >= it1);
  EXPECT_TRUE(it1 < it2);
}

TEST(Utf8CodePointIteratorTest, EmptyString) {
  absl::string_view empty = "";
  auto begin = Utf8CodePointIterator::Begin(empty);
  auto end = Utf8CodePointIterator::End(empty);
  EXPECT_EQ(begin, end);
  EXPECT_TRUE(Utf8CodePoints(empty).empty());
  EXPECT_EQ(std::distance(begin, end), 0);
}

TEST(Utf8CodePointIteratorTest, ValidCharactersForwardAndBackward) {
  absl::string_view str = "A\xC3\xA9\xE6\x96\x87\xF0\x9F\x98\x80";
  auto begin = Utf8CodePointIterator::Begin(str);
  auto end = Utf8CodePointIterator::End(str);

  EXPECT_EQ(std::distance(begin, end), 4);

  auto it = begin;
  EXPECT_THAT(*it, IsOkAndHolds(U'A'));
  EXPECT_THAT(it.utf8(), IsOkAndHolds("A"));
  EXPECT_THAT(it.utf8_size(), IsOkAndHolds(1));

  ++it;
  EXPECT_THAT(*it, IsOkAndHolds(0x00E9));
  EXPECT_THAT(it.utf8(), IsOkAndHolds("\xC3\xA9"));
  EXPECT_THAT(it.utf8_size(), IsOkAndHolds(2));

  ++it;
  EXPECT_THAT(*it, IsOkAndHolds(0x6587));
  EXPECT_THAT(it.utf8(), IsOkAndHolds("\xE6\x96\x87"));
  EXPECT_THAT(it.utf8_size(), IsOkAndHolds(3));

  ++it;
  EXPECT_THAT(*it, IsOkAndHolds(0x1F600));
  EXPECT_THAT(it.utf8(), IsOkAndHolds("\xF0\x9F\x98\x80"));
  EXPECT_THAT(it.utf8_size(), IsOkAndHolds(4));

  ++it;
  EXPECT_EQ(it, end);

  // Retreat
  --it;
  EXPECT_THAT(*it, IsOkAndHolds(0x1F600));
  --it;
  EXPECT_THAT(*it, IsOkAndHolds(0x6587));
  --it;
  EXPECT_THAT(*it, IsOkAndHolds(0x00E9));
  --it;
  EXPECT_THAT(*it, IsOkAndHolds(U'A'));
  EXPECT_EQ(it, begin);
}

TEST(Utf8CodePointIteratorTest, InvalidUtf8Handling) {
  // Incomplete 2-byte lead (\xC2) followed by valid ASCII 'a'
  absl::string_view invalid_str =
      "\xC2"
      "a";
  auto it = Utf8CodePointIterator::Begin(invalid_str);
  auto end = Utf8CodePointIterator::End(invalid_str);

  // First byte is invalid
  EXPECT_THAT(*it, Not(IsOk()));
  EXPECT_THAT(it.utf8(), Not(IsOk()));
  EXPECT_THAT(it.utf8_size(), Not(IsOk()));

  // Advances by 1 byte past the bad byte
  ++it;
  EXPECT_THAT(*it, IsOkAndHolds('a'));
  EXPECT_THAT(it.utf8(), IsOkAndHolds("a"));
  EXPECT_THAT(it.utf8_size(), IsOkAndHolds(1));

  ++it;
  EXPECT_EQ(it, end);

  // Retreat step by step
  --it;
  EXPECT_THAT(*it, IsOkAndHolds('a'));
  --it;
  EXPECT_THAT(*it, Not(IsOk()));
  EXPECT_EQ(it, Utf8CodePointIterator::Begin(invalid_str));
}

TEST(Utf8CodePointIteratorTest, DecodeValid) {
  absl::string_view str = "A\xC3\xA9\xE6\x96\x87\xF0\x9F\x98\x80";
  auto it = Utf8CodePointIterator::Begin(str);

  EXPECT_THAT(it.Decode(), IsOkAndHolds(Pair(U'A', "A")));
  ++it;
  EXPECT_THAT(it.Decode(), IsOkAndHolds(Pair(0x00E9, "\xC3\xA9")));
  ++it;
  EXPECT_THAT(it.Decode(), IsOkAndHolds(Pair(0x6587, "\xE6\x96\x87")));
  ++it;
  EXPECT_THAT(it.Decode(), IsOkAndHolds(Pair(0x1F600, "\xF0\x9F\x98\x80")));
}

TEST(Utf8CodePointIteratorTest, DecodeInvalid) {
  absl::string_view invalid_str =
      "\xC2"
      "a";
  auto it = Utf8CodePointIterator::Begin(invalid_str);

  EXPECT_THAT(it.Decode(), Not(IsOk()));
  ++it;
  EXPECT_THAT(it.Decode(), IsOkAndHolds(Pair('a', "a")));
}

TEST(Utf8CodePointIteratorTest, IsolatedOrphanTrailBytes) {
  // Orphan trail byte '\x80'
  absl::string_view str =
      "a\x80"
      "b";
  auto it = Utf8CodePointIterator::Begin(str);

  EXPECT_THAT(*it, IsOkAndHolds('a'));
  ++it;
  EXPECT_THAT(*it, Not(IsOk()));
  ++it;
  EXPECT_THAT(*it, IsOkAndHolds('b'));
  ++it;
  EXPECT_EQ(it, Utf8CodePointIterator::End(str));
}

TEST(Utf8CodePointIteratorTest, RangeForLoop) {
  absl::string_view str = "A\xC3\xA9";
  std::vector<char32_t> cps;
  for (absl::StatusOr<char32_t> cp : Utf8CodePoints(str)) {
    ABSL_ASSERT_OK(cp);
    cps.push_back(*cp);
  }
  EXPECT_THAT(cps, ElementsAre(U'A', 0x00E9));
}

TEST(Utf8CodePointIteratorTest, ReverseIterator) {
  absl::string_view str = "A\xC3\xA9";
  auto range = Utf8CodePoints(str);
  std::vector<char32_t> reversed;
  for (auto it = range.rbegin(); it != range.rend(); ++it) {
    ABSL_ASSERT_OK(*it);
    reversed.push_back(**it);
  }
  EXPECT_THAT(reversed, ElementsAre(0x00E9, U'A'));
}

}  // namespace
}  // namespace subako_nlp
