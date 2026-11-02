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

#include "subako_nlp/unicode/unicode_string.h"

#include <cstddef>
#include <string>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/status/status_matchers.h"
#include "absl/types/span.h"
#include "benchmark/benchmark.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"

namespace subako_nlp {
namespace {

using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::Eq;
using ::testing::IsEmpty;
using ::testing::Pointwise;

std::vector<int> Range(int start, int end) {
  std::vector<int> range(end - start);
  absl::c_iota(range, 0);
  return range;
}

MATCHER_P(Utf8ToCodePointIndexEq, ustring, "") {
  return ustring.utf8_to_code_point_index(std::get<0>(arg)) == std::get<1>(arg);
}

MATCHER_P(CodePointToUtf8IndexEq, ustring, "") {
  return ustring.code_point_to_utf8_index(std::get<0>(arg)) == std::get<1>(arg);
}

void CheckUtf8ToCodePointIndices(const UnicodeString& text,
                                 absl::Span<const std::size_t> expected) {
  EXPECT_THAT(text.utf8_to_code_point_indices(), ElementsAreArray(expected));
  EXPECT_THAT(Range(0, expected.size()),
              Pointwise(Utf8ToCodePointIndexEq(text), expected));
#ifndef NDEBUG
  EXPECT_DEATH(text.utf8_to_code_point_index(expected.size()), "");
#endif
}

void CheckCodePointToUtf8Indices(const UnicodeString& text,
                                 absl::Span<const std::size_t> expected) {
  EXPECT_THAT(text.code_point_to_utf8_indices(), ElementsAreArray(expected));
  EXPECT_THAT(Range(0, expected.size()),
              Pointwise(CodePointToUtf8IndexEq(text), expected));
#ifndef NDEBUG
  EXPECT_DEATH(text.code_point_to_utf8_index(expected.size()), "");
#endif
}

void CheckUtf8ToCodePointIndices(const UnicodeStringSlice& text,
                                 absl::Span<const std::size_t> expected) {
  EXPECT_THAT(Range(0, expected.size()),
              Pointwise(Utf8ToCodePointIndexEq(text), expected));
}

void CheckCodePointToUtf8Indices(const UnicodeStringSlice& text,
                                 absl::Span<const std::size_t> expected) {
  EXPECT_THAT(Range(0, expected.size()),
              Pointwise(CodePointToUtf8IndexEq(text), expected));
}

TEST(UnicodeStringTest, Ascii) {
  ABSL_ASSERT_OK_AND_ASSIGN(auto text, UnicodeString::FromUTF8("Hello!"));

  EXPECT_EQ(text.utf8_size(), 6);
  EXPECT_EQ(text.size(), 6);

  CheckUtf8ToCodePointIndices(text, {0, 1, 2, 3, 4, 5, 6});
  CheckCodePointToUtf8Indices(text, {0, 1, 2, 3, 4, 5, 6});

  EXPECT_THAT(text.code_points(), ElementsAre('H', 'e', 'l', 'l', 'o', '!'));
}

TEST(UnicodeStringTest, MultiByte) {
  ABSL_ASSERT_OK_AND_ASSIGN(auto text,
                            UnicodeString::FromUTF8("The 😸 in the 🎩."));

  EXPECT_EQ(text.utf8_size(), 21);
  EXPECT_EQ(text.size(), 15);

  CheckUtf8ToCodePointIndices(text, {0, 1, 2,  3,  4,  4,  4,  4,  5,  6,  7,
                                     8, 9, 10, 11, 12, 13, 13, 13, 13, 14, 15});
  CheckCodePointToUtf8Indices(
      text, {0, 1, 2, 3, 4, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 21});

  EXPECT_THAT(text.code_points(),
              ElementsAre('T', 'h', 'e', ' ', U'\U0001F638', ' ', 'i', 'n', ' ',
                          't', 'h', 'e', ' ', U'\U0001F3A9', '.'));
}

TEST(UnicodeStringTest, Ellipsis) {
  ABSL_ASSERT_OK_AND_ASSIGN(auto text, UnicodeString::FromUTF8("…"));
  EXPECT_THAT(text.code_points(), ElementsAre(U'…'));
}

TEST(UnicodeStringTest, CombiningCharacters) {
  ABSL_ASSERT_OK_AND_ASSIGN(auto text1, UnicodeString::FromUTF8("🙌🏾"));
  EXPECT_THAT(text1.code_points(), ElementsAre(U'\U0001F64C', U'\U0001F3FE'));

  ABSL_ASSERT_OK_AND_ASSIGN(auto text2,
                            UnicodeString::FromUTF8("👩‍👩‍👧"));
  EXPECT_THAT(text2.code_points(),
              ElementsAre(U'\U0001F469', U'\U0000200D', U'\U0001F469',
                          U'\U0000200D', U'\U0001F467'));
}

TEST(UnicodeStringTest, SmartQuotes) {
  ABSL_ASSERT_OK_AND_ASSIGN(auto text, UnicodeString::FromUTF8("the ‘?’ icon"));
  EXPECT_THAT(text.code_points(),
              ElementsAre('t', 'h', 'e', ' ', U'\U00002018', '?', U'\U00002019',
                          ' ', 'i', 'c', 'o', 'n'));
}

TEST(UnicodeStringTest, Empty) {
  ABSL_ASSERT_OK_AND_ASSIGN(auto text, UnicodeString::FromUTF8(""));

  EXPECT_EQ(text.utf8_size(), 0);
  EXPECT_EQ(text.size(), 0);

  CheckUtf8ToCodePointIndices(text, {0});
  CheckCodePointToUtf8Indices(text, {0});
  EXPECT_THAT(text, IsEmpty());
  EXPECT_THAT(text.code_points(), IsEmpty());
}

TEST(UnicodeStringSliceTest, Conversion) {
  ABSL_ASSERT_OK_AND_ASSIGN(UnicodeString text,
                            UnicodeString::FromUTF8("The 😸 in the 🎩."));

  UnicodeStringSlice converted(text);

  EXPECT_EQ(converted.utf8_size(), text.utf8_size());
  EXPECT_EQ(converted.size(), text.size());

  EXPECT_THAT(converted.code_points(), ElementsAreArray(text.code_points()));
}

TEST(UnicodeStringTest, Slice) {
  ABSL_ASSERT_OK_AND_ASSIGN(auto text,
                            UnicodeString::FromUTF8("The 😸 in the 🎩."));

  EXPECT_THAT(text.slice(4, 5).str(), Eq("😸"));
  EXPECT_THAT(text.slice(3, 6).str(), Eq(" 😸 "));
  EXPECT_THAT(text.slice(4, 4).str(), Eq(""));

  EXPECT_THAT(text.slice(0, text.size()).str(), Eq(text.str()));
}

TEST(UnicodeStringTest, SuccessiveSlices) {
  ABSL_ASSERT_OK_AND_ASSIGN(auto text,
                            UnicodeString::FromUTF8("The 😸 in the 🎩."));

  EXPECT_THAT(text.slice(0).str(), Eq("The 😸 in the 🎩."));
  EXPECT_THAT(text.slice(0).slice(4).str(), Eq("😸 in the 🎩."));
  EXPECT_THAT(text.slice(0).slice(4).slice(2).str(), Eq("in the 🎩."));
  EXPECT_THAT(text.slice(0).slice(4).slice(2).slice(7).str(), Eq("🎩."));
  EXPECT_THAT(text.slice(0).slice(4).slice(2).slice(7).slice(2).str(),
              IsEmpty());
}

TEST(UnicodeStringTest, Utf8Slice_Ascii) {
  ABSL_ASSERT_OK_AND_ASSIGN(auto text, UnicodeString::FromUTF8("test"));

  EXPECT_EQ(text.utf8_slice(0), "test");
  EXPECT_EQ(text.utf8_slice(1), "est");
  EXPECT_EQ(text.utf8_slice(2), "st");
  EXPECT_EQ(text.utf8_slice(3), "t");
  EXPECT_EQ(text.utf8_slice(0, 0), "");
  EXPECT_EQ(text.utf8_slice(0, 1), "t");
  EXPECT_EQ(text.utf8_slice(0, 2), "te");
  EXPECT_EQ(text.utf8_slice(0, 3), "tes");
  EXPECT_EQ(text.utf8_slice(0, 4), "test");
  EXPECT_EQ(text.utf8_slice(1, 1), "");
  EXPECT_EQ(text.utf8_slice(1, 2), "e");
  EXPECT_EQ(text.utf8_slice(1, 3), "es");
  EXPECT_EQ(text.utf8_slice(1, 4), "est");
  EXPECT_EQ(text.utf8_slice(2, 2), "");
  EXPECT_EQ(text.utf8_slice(2, 3), "s");
  EXPECT_EQ(text.utf8_slice(2, 4), "st");
  EXPECT_EQ(text.utf8_slice(3, 3), "");
  EXPECT_EQ(text.utf8_slice(3, 4), "t");
}

TEST(UnicodeStringTest, Utf8Slice) {
  ABSL_ASSERT_OK_AND_ASSIGN(auto text, UnicodeString::FromUTF8("テストab"));

  EXPECT_EQ(text.utf8_slice(0), "テストab");
  EXPECT_EQ(text.utf8_slice(1), "ストab");
  EXPECT_EQ(text.utf8_slice(2), "トab");
  EXPECT_EQ(text.utf8_slice(3), "ab");
  EXPECT_EQ(text.utf8_slice(4), "b");
  EXPECT_EQ(text.utf8_slice(0, 1), "テ");
  EXPECT_EQ(text.utf8_slice(1, 2), "ス");
  EXPECT_EQ(text.utf8_slice(2, 3), "ト");
  EXPECT_EQ(text.utf8_slice(3, 4), "a");
  EXPECT_EQ(text.utf8_slice(4, 5), "b");
  EXPECT_EQ(text.utf8_slice(0, 3), "テスト");
  EXPECT_EQ(text.utf8_slice(1, 3), "スト");
}

TEST(UnicodeStringTest, Utf8CodePointAscii) {
  ABSL_ASSERT_OK_AND_ASSIGN(auto text, UnicodeString::FromUTF8("test"));

  EXPECT_EQ(text.utf8_code_point(0), "t");
  EXPECT_EQ(text.utf8_code_point(1), "e");
  EXPECT_EQ(text.utf8_code_point(2), "s");
  EXPECT_EQ(text.utf8_code_point(3), "t");
}

TEST(UnicodeStringTest, Utf8CodePoint) {
  ABSL_ASSERT_OK_AND_ASSIGN(auto text, UnicodeString::FromUTF8("テストab"));

  EXPECT_EQ(text.utf8_code_point(0), "テ");
  EXPECT_EQ(text.utf8_code_point(1), "ス");
  EXPECT_EQ(text.utf8_code_point(2), "ト");
  EXPECT_EQ(text.utf8_code_point(3), "a");
  EXPECT_EQ(text.utf8_code_point(4), "b");
}

TEST(UnicodeStringTest, Utf8Front_1Byte) {
  ABSL_ASSERT_OK_AND_ASSIGN(auto text, UnicodeString::FromUTF8("carrot"));

  EXPECT_EQ(text.utf8_front(), "c");
}

TEST(UnicodeStringTest, Utf8Front_4Bytes) {
  ABSL_ASSERT_OK_AND_ASSIGN(auto text, UnicodeString::FromUTF8("🥕&🦯"));

  EXPECT_EQ(text.utf8_front(), "🥕");
  EXPECT_EQ(text.slice(2).utf8_front(), "🦯");
}

TEST(UnicodeStringTest, Utf8Back_1Byte) {
  ABSL_ASSERT_OK_AND_ASSIGN(auto text, UnicodeString::FromUTF8("carrot"));

  EXPECT_EQ(text.utf8_back(), "t");
}

TEST(UnicodeStringTest, Utf8Back_4Bytes) {
  ABSL_ASSERT_OK_AND_ASSIGN(auto text, UnicodeString::FromUTF8("🥕&🦯"));

  EXPECT_EQ(text.utf8_back(), "🦯");
  EXPECT_EQ(text.slice(0, 1).utf8_back(), "🥕");
}

TEST(UnicodeStringSliceTest, Ascii) {
  ABSL_ASSERT_OK_AND_ASSIGN(auto text, UnicodeString::FromUTF8("Hello!"));
  auto slice = UnicodeStringSlice(text);

  EXPECT_EQ(slice.utf8_size(), 6);
  EXPECT_EQ(slice.size(), 6);

  CheckUtf8ToCodePointIndices(slice, {0, 1, 2, 3, 4, 5, 6});
  CheckCodePointToUtf8Indices(slice, {0, 1, 2, 3, 4, 5, 6});

  EXPECT_THAT(slice.code_points(), ElementsAre('H', 'e', 'l', 'l', 'o', '!'));
}

TEST(UnicodeStringSliceTest, MultiByte) {
  ABSL_ASSERT_OK_AND_ASSIGN(auto text,
                            UnicodeString::FromUTF8("The 😸 in the 🎩."));
  auto slice = UnicodeStringSlice(text);

  EXPECT_EQ(slice.utf8_size(), 21);
  EXPECT_EQ(slice.size(), 15);

  CheckUtf8ToCodePointIndices(slice,
                              {0, 1, 2,  3,  4,  4,  4,  4,  5,  6,  7,
                               8, 9, 10, 11, 12, 13, 13, 13, 13, 14, 15});
  CheckCodePointToUtf8Indices(
      slice, {0, 1, 2, 3, 4, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 21});

  EXPECT_THAT(slice.code_points(),
              ElementsAre('T', 'h', 'e', ' ', U'\U0001F638', ' ', 'i', 'n', ' ',
                          't', 'h', 'e', ' ', U'\U0001F3A9', '.'));
}

TEST(UnicodeStringSliceTest, Ellipsis) {
  ABSL_ASSERT_OK_AND_ASSIGN(auto text, UnicodeString::FromUTF8("…"));
  auto slice = UnicodeStringSlice(text);
  EXPECT_THAT(slice.code_points(), ElementsAre(U'…'));
}

TEST(UnicodeStringSliceTest, CombiningCharacters) {
  ABSL_ASSERT_OK_AND_ASSIGN(auto text1, UnicodeString::FromUTF8("🙌🏾"));
  EXPECT_THAT(UnicodeStringSlice(text1).code_points(),
              ElementsAre(U'\U0001F64C', U'\U0001F3FE'));

  ABSL_ASSERT_OK_AND_ASSIGN(auto text2,
                            UnicodeString::FromUTF8("👩‍👩‍👧"));
  EXPECT_THAT(UnicodeStringSlice(text2).code_points(),
              ElementsAre(U'\U0001F469', U'\U0000200D', U'\U0001F469',
                          U'\U0000200D', U'\U0001F467'));
}

TEST(UnicodeStringSliceTest, SmartQuotes) {
  ABSL_ASSERT_OK_AND_ASSIGN(auto text, UnicodeString::FromUTF8("the ‘?’ icon"));
  EXPECT_THAT(UnicodeStringSlice(text).code_points(),
              ElementsAre('t', 'h', 'e', ' ', U'\U00002018', '?', U'\U00002019',
                          ' ', 'i', 'c', 'o', 'n'));
}

TEST(UnicodeStringSliceTest, Empty) {
  ABSL_ASSERT_OK_AND_ASSIGN(auto text, UnicodeString::FromUTF8(""));
  auto slice = UnicodeStringSlice(text);

  EXPECT_EQ(slice.utf8_size(), 0);
  EXPECT_EQ(slice.size(), 0);

  CheckUtf8ToCodePointIndices(slice, {0});
  CheckCodePointToUtf8Indices(slice, {0});
  EXPECT_THAT(slice, IsEmpty());
  EXPECT_THAT(slice.code_points(), IsEmpty());
}

TEST(UnicodeStringSliceTest, Utf8Slice) {
  ABSL_ASSERT_OK_AND_ASSIGN(auto src, UnicodeString::FromUTF8("テストab"));
  UnicodeStringSlice text = src.slice(1);

  EXPECT_EQ(text.utf8_slice(0), "ストab");
  EXPECT_EQ(text.utf8_slice(1), "トab");
  EXPECT_EQ(text.utf8_slice(2), "ab");
  EXPECT_EQ(text.utf8_slice(3), "b");
  EXPECT_EQ(text.utf8_slice(0, 1), "ス");
  EXPECT_EQ(text.utf8_slice(1, 2), "ト");
  EXPECT_EQ(text.utf8_slice(2, 3), "a");
  EXPECT_EQ(text.utf8_slice(3, 4), "b");
  EXPECT_EQ(text.utf8_slice(0, 3), "ストa");
  EXPECT_EQ(text.utf8_slice(0, 2), "スト");
}

TEST(UnicodeStringSliceTest, Utf8CodePointAscii) {
  ABSL_ASSERT_OK_AND_ASSIGN(auto text, UnicodeString::FromUTF8("test"));
  auto slice = UnicodeStringSlice(text);

  EXPECT_EQ(slice.utf8_code_point(0), "t");
  EXPECT_EQ(slice.utf8_code_point(1), "e");
  EXPECT_EQ(slice.utf8_code_point(2), "s");
  EXPECT_EQ(slice.utf8_code_point(3), "t");
}

TEST(UnicodeStringSliceTest, Utf8CodePoint) {
  ABSL_ASSERT_OK_AND_ASSIGN(auto text, UnicodeString::FromUTF8("テストab"));
  auto slice = UnicodeStringSlice(text);

  EXPECT_EQ(slice.utf8_code_point(0), "テ");
  EXPECT_EQ(slice.utf8_code_point(1), "ス");
  EXPECT_EQ(slice.utf8_code_point(2), "ト");
  EXPECT_EQ(slice.utf8_code_point(3), "a");
  EXPECT_EQ(slice.utf8_code_point(4), "b");
}

TEST(UnicodeStringSliceTest, Utf8Front_1Byte) {
  ABSL_ASSERT_OK_AND_ASSIGN(auto text, UnicodeString::FromUTF8("carrot"));
  auto slice = UnicodeStringSlice(text);

  EXPECT_EQ(slice.utf8_front(), "c");
}

TEST(UnicodeStringSliceTest, Utf8Front_4Bytes) {
  ABSL_ASSERT_OK_AND_ASSIGN(auto text, UnicodeString::FromUTF8("🥕&🦯"));
  auto slice = UnicodeStringSlice(text);

  EXPECT_EQ(slice.utf8_front(), "🥕");
  EXPECT_EQ(slice.slice(2).utf8_front(), "🦯");
}

TEST(UnicodeStringSliceTest, Utf8Back_1Byte) {
  ABSL_ASSERT_OK_AND_ASSIGN(auto text, UnicodeString::FromUTF8("carrot"));
  auto slice = UnicodeStringSlice(text);

  EXPECT_EQ(slice.utf8_back(), "t");
}

TEST(UnicodeStringSliceTest, Utf8Back_4Bytes) {
  ABSL_ASSERT_OK_AND_ASSIGN(auto text, UnicodeString::FromUTF8("🥕&🦯"));
  auto slice = UnicodeStringSlice(text);

  EXPECT_EQ(slice.utf8_back(), "🦯");
  EXPECT_EQ(slice.slice(0, 1).utf8_back(), "🥕");
}

constexpr char kBenchmarkStr[] =
    "😸😸😸😸🎩😸😸😸😸🎩😸😸😸😸😸😸😸😸😸"
    "😸😸😸😸テストabThe 😸 in the 🎩🎩🎩🎩.";

void BM_FromUTF8(benchmark::State& state) {
  std::string str;
  for (size_t i = 0, n = state.range(0); i < n; ++i) {
    str.append(kBenchmarkStr);
  }
  for (auto _ : state) {
    benchmark::DoNotOptimize(UnicodeString::FromUTF8(str).value());
  }
}

void BM_SliceStr(benchmark::State& state) {
  const auto str = UnicodeString::FromUTF8(kBenchmarkStr).value();
  for (auto _ : state) {
    const auto utf8_str = str.slice(state.range(0)).str();
    benchmark::DoNotOptimize(utf8_str.data());
    benchmark::DoNotOptimize(utf8_str.size());
  }
}

void BM_Utf8Slice(benchmark::State& state) {
  const auto str = UnicodeString::FromUTF8(kBenchmarkStr).value();
  for (auto _ : state) {
    const auto utf8_str = str.utf8_slice(state.range(0));
    benchmark::DoNotOptimize(utf8_str.data());
    benchmark::DoNotOptimize(utf8_str.size());
  }
}

BENCHMARK(BM_FromUTF8)->Range(1, 4);
BENCHMARK(BM_SliceStr)->Range(0, 20);
BENCHMARK(BM_Utf8Slice)->Range(0, 20);

}  // namespace
}  // namespace subako_nlp
