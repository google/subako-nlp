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

#include "subako_nlp/unicode/utf8_fold_case.h"

#include <string>

#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/unicode/icu_edits.h"
#include "unicode/edits.h"
#include "unicode/stringoptions.h"

namespace subako_nlp {
namespace {

using ::absl_testing::IsOkAndHolds;

TEST(Utf8FoldCaseTest, BasicAscii) {
  std::string output;
  ABSL_EXPECT_OK(Utf8FoldCase("", output));
  EXPECT_EQ(output, "");

  ABSL_EXPECT_OK(Utf8FoldCase("HELLO WORLD", output));
  EXPECT_EQ(output, "hello world");

  ABSL_EXPECT_OK(Utf8FoldCase("hello world", output));
  EXPECT_EQ(output, "hello world");

  ABSL_EXPECT_OK(Utf8FoldCase("HeLLo WoRLd", output));
  EXPECT_EQ(output, "hello world");

  ABSL_EXPECT_OK(Utf8FoldCase("12345 !@#$%^&*()_+ \t\n", output));
  EXPECT_EQ(output, "12345 !@#$%^&*()_+ \t\n");
}

TEST(Utf8FoldCaseTest, UnicodeAccentsAndScripts) {
  std::string output;

  // Accented Latin.
  ABSL_EXPECT_OK(Utf8FoldCase("ÉLÈVE", output));
  EXPECT_EQ(output, "élève");

  ABSL_EXPECT_OK(Utf8FoldCase("CAFÉ", output));
  EXPECT_EQ(output, "café");

  ABSL_EXPECT_OK(Utf8FoldCase("NAÏVE", output));
  EXPECT_EQ(output, "naïve");

  ABSL_EXPECT_OK(Utf8FoldCase("ÅNGSTRÖM", output));
  EXPECT_EQ(output, "ångström");

  // German sharp S (both small and capital).
  // In Unicode full case folding, U+00DF ('ß') folds to "ss".
  ABSL_EXPECT_OK(Utf8FoldCase("STRAßE", output));
  EXPECT_EQ(output, "strasse");

  ABSL_EXPECT_OK(Utf8FoldCase("GROß", output));
  EXPECT_EQ(output, "gross");

  ABSL_EXPECT_OK(Utf8FoldCase("GROSS", output));
  EXPECT_EQ(output, "gross");

  // U+1E9E (capital sharp S 'ẞ') also folds to "ss".
  ABSL_EXPECT_OK(Utf8FoldCase("ẞ", output));
  EXPECT_EQ(output, "ss");

  // Greek: Both capital sigma 'Σ' (U+03A3) and final sigma 'ς' (U+03C2) fold
  // to small sigma 'σ' (U+03C3) for caseless matching.
  ABSL_EXPECT_OK(Utf8FoldCase("ΣΙΓΜΑ", output));
  EXPECT_EQ(output, "σιγμα");

  ABSL_EXPECT_OK(Utf8FoldCase("ὈΔΥΣΣΕΎΣ", output));
  EXPECT_EQ(output, "ὀδυσσεύσ");

  ABSL_EXPECT_OK(Utf8FoldCase("ς", output));
  EXPECT_EQ(output, "σ");

  ABSL_EXPECT_OK(Utf8FoldCase("Σ", output));
  EXPECT_EQ(output, "σ");

  ABSL_EXPECT_OK(Utf8FoldCase("Ω", output));
  EXPECT_EQ(output, "ω");

  // Cyrillic.
  ABSL_EXPECT_OK(Utf8FoldCase("МОСКВА", output));
  EXPECT_EQ(output, "москва");

  ABSL_EXPECT_OK(Utf8FoldCase("Привет, Мир!", output));
  EXPECT_EQ(output, "привет, мир!");

  // Ligatures.
  // U+FB01 ('ﬁ') folds to "fi", U+FB02 ('ﬂ') folds to "fl".
  ABSL_EXPECT_OK(Utf8FoldCase("ﬁ", output));
  EXPECT_EQ(output, "fi");

  ABSL_EXPECT_OK(Utf8FoldCase("ﬂ", output));
  EXPECT_EQ(output, "fl");

  // Non-cased scripts (CJK, Arabic, Hebrew, Emoji) remain unchanged.
  ABSL_EXPECT_OK(Utf8FoldCase("你好世界", output));
  EXPECT_EQ(output, "你好世界");

  ABSL_EXPECT_OK(Utf8FoldCase("こんにちは", output));
  EXPECT_EQ(output, "こんにちは");

  ABSL_EXPECT_OK(Utf8FoldCase("שלום", output));
  EXPECT_EQ(output, "שלום");

  ABSL_EXPECT_OK(Utf8FoldCase("مرحبا", output));
  EXPECT_EQ(output, "مرحبا");

  ABSL_EXPECT_OK(Utf8FoldCase("😀🎉🚀", output));
  EXPECT_EQ(output, "😀🎉🚀");

  // Mixed scripts.
  ABSL_EXPECT_OK(Utf8FoldCase("HELLO 世界! STRAßE #1 🚀", output));
  EXPECT_EQ(output, "hello 世界! strasse #1 🚀");
}

TEST(Utf8FoldCaseTest, OptionsTurkic) {
  std::string output;

  // Under U_FOLD_CASE_DEFAULT:
  // 'I' folds to 'i', 'İ' (U+0130, capital I with dot) folds to 'i\u0307'.
  ABSL_EXPECT_OK(Utf8FoldCase(U_FOLD_CASE_DEFAULT, "I", output));
  EXPECT_EQ(output, "i");

  ABSL_EXPECT_OK(Utf8FoldCase(U_FOLD_CASE_DEFAULT, "İ", output));
  EXPECT_EQ(output, "i\u0307");

  // Under U_FOLD_CASE_EXCLUDE_SPECIAL_I:
  // Uppercase 'I' maps to lowercase dotless 'ı' (U+0131 Latin Small Letter
  // Dotless I), and 'İ' maps to 'i'.
  ABSL_EXPECT_OK(Utf8FoldCase(U_FOLD_CASE_EXCLUDE_SPECIAL_I, "I", output));
  EXPECT_EQ(output, "ı");  // U+0131 Latin Small Letter Dotless I

  ABSL_EXPECT_OK(Utf8FoldCase(U_FOLD_CASE_EXCLUDE_SPECIAL_I, "İ", output));
  EXPECT_EQ(output, "i");
}

TEST(Utf8FoldCaseTest, InPlaceOverload) {
  std::string text = "HELLO WORLD";
  ABSL_EXPECT_OK(Utf8FoldCase(text));
  EXPECT_EQ(text, "hello world");

  // In-place expanding transformation ("ß" -> "ss").
  text = "STRAß";
  ABSL_EXPECT_OK(Utf8FoldCase(text));
  EXPECT_EQ(text, "strass");

  // In-place with options.
  text = "I";
  ABSL_EXPECT_OK(Utf8FoldCase(U_FOLD_CASE_EXCLUDE_SPECIAL_I, text));
  EXPECT_EQ(text, "ı");  // U+0131 Latin Small Letter Dotless I
}

TEST(Utf8FoldCaseTest, AliasingSameBuffer) {
  // Exact same string passed as input and output.
  std::string text = "HELLO WORLD";
  ABSL_EXPECT_OK(Utf8FoldCase(text, text));
  EXPECT_EQ(text, "hello world");

  // Substring aliased with destination string.
  text = "PREFIX_HELLO_WORLD_SUFFIX";
  absl::string_view sub =
      absl::string_view(text).substr(7, 11);  // "HELLO_WORLD"
  ABSL_EXPECT_OK(Utf8FoldCase(sub, text));
  EXPECT_EQ(text, "hello_world");
}

TEST(Utf8FoldCaseTest, EditsTrackingUnchanged) {
  icu::Edits edits;
  std::string output;
  ABSL_EXPECT_OK(Utf8FoldCase("hello world", output, &edits));
  EXPECT_EQ(output, "hello world");
  EXPECT_FALSE(edits.hasChanges());
  EXPECT_EQ(edits.lengthDelta(), 0);
}

TEST(Utf8FoldCaseTest, EditsTrackingSameLengthChanges) {
  icu::Edits edits;
  std::string output;
  ABSL_EXPECT_OK(Utf8FoldCase("ABC", output, &edits));
  EXPECT_EQ(output, "abc");
  EXPECT_TRUE(edits.hasChanges());
  EXPECT_EQ(edits.lengthDelta(), 0);

  icu::Edits::Iterator it = edits.getFineIterator();
  EXPECT_THAT(MapForward(it, 0), IsOkAndHolds(0));
  EXPECT_THAT(MapForward(it, 1), IsOkAndHolds(1));
  EXPECT_THAT(MapForward(it, 2), IsOkAndHolds(2));
  EXPECT_THAT(MapForward(it, 3), IsOkAndHolds(3));

  EXPECT_THAT(MapBack(it, 0), IsOkAndHolds(0));
  EXPECT_THAT(MapBack(it, 1), IsOkAndHolds(1));
  EXPECT_THAT(MapBack(it, 2), IsOkAndHolds(2));
  EXPECT_THAT(MapBack(it, 3), IsOkAndHolds(3));
}

TEST(Utf8FoldCaseTest, EditsTrackingLengthChanging) {
  // Capital sharp S 'ẞ' (U+1E9E) is 3 bytes in UTF-8 (0xE1, 0xBA, 0x9E).
  // Case folding maps it to "ss" (2 bytes).
  icu::Edits edits;
  std::string output;
  ABSL_EXPECT_OK(Utf8FoldCase("AẞB", output, &edits));
  EXPECT_EQ(output, "assb");
  EXPECT_TRUE(edits.hasChanges());
  EXPECT_EQ(edits.lengthDelta(), -1);

  // Input byte offsets:
  // [0..1): 'A'
  // [1..4): 'ẞ' (3 bytes)
  // [4..5): 'B'
  // Output byte offsets:
  // [0..1): 'a'
  // [1..3): "ss" (2 bytes)
  // [3..4): 'b'
  icu::Edits::Iterator it = edits.getFineIterator();
  EXPECT_THAT(MapForward(it, 0), IsOkAndHolds(0));
  EXPECT_THAT(MapForward(it, 1), IsOkAndHolds(1));
  EXPECT_THAT(MapForward(it, 4), IsOkAndHolds(3));
  EXPECT_THAT(MapForward(it, 5), IsOkAndHolds(4));

  EXPECT_THAT(MapBack(it, 0), IsOkAndHolds(0));
  EXPECT_THAT(MapBack(it, 1), IsOkAndHolds(1));
  EXPECT_THAT(MapBack(it, 3), IsOkAndHolds(4));
  EXPECT_THAT(MapBack(it, 4), IsOkAndHolds(5));
}

TEST(Utf8FoldCaseTest, InPlaceWithEdits) {
  std::string text = "HELLO";
  icu::Edits edits;
  ABSL_EXPECT_OK(Utf8FoldCase(text, &edits));
  EXPECT_EQ(text, "hello");
  EXPECT_TRUE(edits.hasChanges());
  EXPECT_EQ(edits.lengthDelta(), 0);

  // In-place with options and edits: 'I' -> 'ı' (1 byte -> 2 bytes)
  // 'ı' is U+0131 Latin Small Letter Dotless I.
  text = "I";
  edits.reset();
  ABSL_EXPECT_OK(Utf8FoldCase(U_FOLD_CASE_EXCLUDE_SPECIAL_I, text, &edits));
  EXPECT_EQ(text, "ı");  // U+0131 Latin Small Letter Dotless I
  EXPECT_TRUE(edits.hasChanges());
  EXPECT_EQ(edits.lengthDelta(), 1);

  // In-place unchanged: 'ı' (U+0131 Latin Small Letter Dotless I) is already
  // case-folded under Turkic options.
  edits.reset();
  ABSL_EXPECT_OK(Utf8FoldCase(U_FOLD_CASE_EXCLUDE_SPECIAL_I, text, &edits));
  EXPECT_EQ(text, "ı");  // U+0131 Latin Small Letter Dotless I
  EXPECT_FALSE(edits.hasChanges());
}

TEST(Utf8FoldCaseTest, OptionsWithEdits) {
  icu::Edits edits;
  std::string output;
  ABSL_EXPECT_OK(
      Utf8FoldCase(U_FOLD_CASE_EXCLUDE_SPECIAL_I, "HELLO", output, &edits));
  EXPECT_EQ(output, "hello");
  EXPECT_TRUE(edits.hasChanges());

  output.clear();
  edits.reset();
  ABSL_EXPECT_OK(
      Utf8FoldCase(U_FOLD_CASE_EXCLUDE_SPECIAL_I, "ı", output, &edits));
  EXPECT_EQ(output, "ı");  // U+0131 Latin Small Letter Dotless I
  EXPECT_FALSE(edits.hasChanges());
}

}  // namespace
}  // namespace subako_nlp
