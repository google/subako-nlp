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

#include "subako_nlp/unicode/utf8_segment_by_predicate_iterator.h"

#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"

namespace subako_nlp {
namespace {

using ::testing::ElementsAre;
using ::testing::Pair;

static_assert(std::input_iterator<Utf8SegmentByPredicateIterator>);

TEST(Utf8SegmentByPredicateIteratorTest, EmptyString) {
  absl::string_view empty = "";
  auto is_a = [](char32_t c) { return c == U'a'; };
  auto begin = Utf8SegmentByPredicateIterator::Begin(empty, is_a);
  auto end = Utf8SegmentByPredicateIterator::End();
  EXPECT_EQ(begin, end);
  EXPECT_EQ(begin, Utf8SegmentByPredicateIterator::End(empty));
  EXPECT_EQ(std::distance(begin, end), 0);

  Utf8SegmentsByPredicate range(empty, is_a);
  EXPECT_TRUE(range.empty());
  EXPECT_EQ(range.begin(), range.end());
}

TEST(Utf8SegmentByPredicateIteratorTest, FirstSpan) {
  std::string text("aardvark");
  auto is_a = [](char32_t c) { return c == U'a'; };

  auto begin = Utf8SegmentByPredicateIterator::Begin(text, is_a);
  auto end = Utf8SegmentByPredicateIterator::End();
  std::vector<std::pair<absl::string_view, bool>> results(begin, end);

  EXPECT_THAT(results, ElementsAre(Pair("aa", true), Pair("rdv", false),
                                   Pair("a", true), Pair("rk", false)));
}

TEST(Utf8SegmentByPredicateIteratorTest, FirstSpanNot) {
  std::string text("baboon");
  auto is_a = [](char32_t c) { return c == U'a'; };

  auto begin = Utf8SegmentByPredicateIterator::Begin(text, is_a);
  auto end = Utf8SegmentByPredicateIterator::End();
  std::vector<std::pair<absl::string_view, bool>> results(begin, end);

  EXPECT_THAT(results, ElementsAre(Pair("b", false), Pair("a", true),
                                   Pair("boon", false)));
}

TEST(Utf8SegmentByPredicateIteratorTest, CallableLambda) {
  std::string text("aardvark");
  auto is_a = [](char32_t c) { return c == U'a'; };
  std::vector<std::pair<absl::string_view, bool>> results;
  for (auto [segment, matches] : Utf8SegmentsByPredicate(text, is_a)) {
    results.emplace_back(segment, matches);
  }
  EXPECT_THAT(results, ElementsAre(Pair("aa", true), Pair("rdv", false),
                                   Pair("a", true), Pair("rk", false)));
}

TEST(Utf8SegmentByPredicateIteratorTest, TemporaryLambda) {
  std::string text("aardvark");
  std::vector<std::pair<absl::string_view, bool>> results;
  for (auto [segment, matches] :
       Utf8SegmentsByPredicate(text, [](char32_t c) { return c == U'a'; })) {
    results.emplace_back(segment, matches);
  }
  EXPECT_THAT(results, ElementsAre(Pair("aa", true), Pair("rdv", false),
                                   Pair("a", true), Pair("rk", false)));
}

TEST(Utf8SegmentByPredicateIteratorTest, SingleCharacterMatch) {
  std::string text("a");
  auto is_a = [](char32_t c) { return c == U'a'; };
  auto begin = Utf8SegmentByPredicateIterator::Begin(text, is_a);
  auto end = Utf8SegmentByPredicateIterator::End();
  std::vector<std::pair<absl::string_view, bool>> results(begin, end);
  EXPECT_THAT(results, ElementsAre(Pair("a", true)));
}

TEST(Utf8SegmentByPredicateIteratorTest, SingleCharacterNoMatch) {
  std::string text("b");
  auto is_a = [](char32_t c) { return c == U'a'; };
  auto begin = Utf8SegmentByPredicateIterator::Begin(text, is_a);
  auto end = Utf8SegmentByPredicateIterator::End();
  std::vector<std::pair<absl::string_view, bool>> results(begin, end);
  EXPECT_THAT(results, ElementsAre(Pair("b", false)));
}

TEST(Utf8SegmentByPredicateIteratorTest, AllMatch) {
  std::string text("aaaa");
  auto is_a = [](char32_t c) { return c == U'a'; };
  auto begin = Utf8SegmentByPredicateIterator::Begin(text, is_a);
  auto end = Utf8SegmentByPredicateIterator::End();
  std::vector<std::pair<absl::string_view, bool>> results(begin, end);
  EXPECT_THAT(results, ElementsAre(Pair("aaaa", true)));
}

TEST(Utf8SegmentByPredicateIteratorTest, NoneMatch) {
  std::string text("bbbb");
  auto is_a = [](char32_t c) { return c == U'a'; };
  auto begin = Utf8SegmentByPredicateIterator::Begin(text, is_a);
  auto end = Utf8SegmentByPredicateIterator::End();
  std::vector<std::pair<absl::string_view, bool>> results(begin, end);
  EXPECT_THAT(results, ElementsAre(Pair("bbbb", false)));
}

TEST(Utf8SegmentByPredicateIteratorTest, PostIncrement) {
  std::string text("ab");
  auto is_a = [](char32_t c) { return c == U'a'; };
  auto it = Utf8SegmentByPredicateIterator::Begin(text, is_a);

  auto it1 = it++;
  EXPECT_EQ(*it1, (std::pair<absl::string_view, bool>("a", true)));
  EXPECT_EQ(*it, (std::pair<absl::string_view, bool>("b", false)));
}

TEST(Utf8SegmentByPredicateIteratorTest, AccessorMethods) {
  std::string text("hello123world");
  auto is_digit = [](char32_t c) { return c >= '0' && c <= '9'; };
  auto it = Utf8SegmentByPredicateIterator::Begin(text, is_digit);

  EXPECT_EQ(it.utf8(), "hello");
  EXPECT_EQ(it.utf8_size(), 5);
  EXPECT_FALSE(it.predicate_result());

  ++it;
  EXPECT_EQ(it.utf8(), "123");
  EXPECT_EQ(it.utf8_size(), 3);
  EXPECT_TRUE(it.predicate_result());

  ++it;
  EXPECT_EQ(it.utf8(), "world");
  EXPECT_EQ(it.utf8_size(), 5);
  EXPECT_FALSE(it.predicate_result());

  ++it;
  EXPECT_EQ(it, Utf8SegmentByPredicateIterator::End());
}

TEST(Utf8SegmentByPredicateIteratorTest, AlternatingSegments) {
  std::string text("123abc456def789");
  auto is_digit = [](char32_t c) { return c >= '0' && c <= '9'; };
  auto begin = Utf8SegmentByPredicateIterator::Begin(text, is_digit);
  auto end = Utf8SegmentByPredicateIterator::End();
  std::vector<std::pair<absl::string_view, bool>> results(begin, end);

  EXPECT_THAT(results, ElementsAre(Pair("123", true), Pair("abc", false),
                                   Pair("456", true), Pair("def", false),
                                   Pair("789", true)));
}

TEST(Utf8SegmentByPredicateIteratorTest, MixedPunctuationAndWords) {
  std::string text("!!!hello???world!!!");
  auto is_punct = [](char32_t c) { return c == U'!' || c == U'?'; };
  auto begin = Utf8SegmentByPredicateIterator::Begin(text, is_punct);
  auto end = Utf8SegmentByPredicateIterator::End();
  std::vector<std::pair<absl::string_view, bool>> results(begin, end);

  EXPECT_THAT(results, ElementsAre(Pair("!!!", true), Pair("hello", false),
                                   Pair("???", true), Pair("world", false),
                                   Pair("!!!", true)));
}

}  // namespace
}  // namespace subako_nlp
