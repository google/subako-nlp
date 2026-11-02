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

#include "subako_nlp/unicode/utf8_normalize.h"

#include <string>

#include "absl/status/status_matchers.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/unicode/icu_edits.h"
#include "unicode/edits.h"

namespace subako_nlp {
namespace {

using ::absl_testing::IsOkAndHolds;

TEST(Utf8NormalizeTest, Utf8IsNFCNormalized) {
  EXPECT_THAT(Utf8IsNFCNormalized("fiancé"), IsOkAndHolds(true));
  EXPECT_THAT(Utf8IsNFCNormalized("fiance\u0301"), IsOkAndHolds(false));
}

TEST(Utf8NormalizeTest, Utf8NormalizeToNFC) {
  constexpr char kNormalized[] = "fiancé";

  std::string text = "fiancé";
  ABSL_EXPECT_OK(Utf8NormalizeToNFC(&text));
  EXPECT_EQ(text, kNormalized);

  text = "fiance\u0301";
  ABSL_EXPECT_OK(Utf8NormalizeToNFC(&text));
  EXPECT_EQ(text, kNormalized);
}

TEST(Utf8NormalizeTest, Normalization) {
  std::string normalized;
  ABSL_ASSERT_OK(Utf8NormalizeToNFC("\u1E0B\u0323", &normalized));
  EXPECT_EQ("\u1E0D\u0307", normalized);
}

TEST(Utf8NormalizeTest, DevanagariNormalization) {
  // NFD form of characters present in Character exclusion table
  // (http://www.unicode.org/Public/UCD/latest/ucd/CompositionExclusions.txt)
  // is not composed to NFC by NormalizeToGNFC.
  std::string normalized;
  ABSL_ASSERT_OK(Utf8NormalizeToNFC("\u0921\u093c", &normalized));
  EXPECT_EQ("\u0921\u093c", normalized);
}

TEST(Utf8NormalizeTest, DevanagariNormalization2) {
  // Characters present in Character exclusion table
  // (http://www.unicode.org/Public/UCD/latest/ucd/CompositionExclusions.txt)
  // are decomposed when processed by NormalizeToGNFC.
  std::string normalized;
  ABSL_ASSERT_OK(Utf8NormalizeToNFC("\u095c", &normalized));
  EXPECT_EQ("\u0921\u093c", normalized);
}

// Basic test that offsets are output
TEST(Utf8NormalizeTest, NormalizationWithOffsets) {
  std::string normalized;
  icu::Edits edits;
  // e with COMBINING ACUTE ACCENT
  ABSL_ASSERT_OK(Utf8NormalizeToNFC("e\u0301", &normalized, &edits));
  EXPECT_EQ("é", normalized);

  icu::Edits::Iterator it = edits.getFineIterator();
  // [0..3) --> [0..2)
  EXPECT_THAT(MapForward(it, 0), IsOkAndHolds(0));
  EXPECT_THAT(MapBack(it, 0), IsOkAndHolds(0));
  EXPECT_THAT(MapForward(it, 3), IsOkAndHolds(2));
  EXPECT_THAT(MapBack(it, 2), IsOkAndHolds(3));
}

TEST(Utf8NormalizeTest, Utf8NormalizeToNFD) {
  constexpr char kNormalized[] = "lóòtóọ́ ni pé ọjọ́ gbogbo ni ti olè";

  std::string text = "lóòtóọ́ ni pé ọjọ́ gbogbo ni ti olè";
  EXPECT_NE(text, kNormalized);
  ABSL_EXPECT_OK(Utf8NormalizeToNFD(&text));
  EXPECT_EQ(text, kNormalized);
}
}  // namespace
}  // namespace subako_nlp
