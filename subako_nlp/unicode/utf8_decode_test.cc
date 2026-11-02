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

#include "subako_nlp/unicode/utf8_decode.h"

#include <cstddef>

#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"

namespace subako_nlp {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::testing::ElementsAreArray;
using ::testing::Eq;
using ::testing::IsEmpty;
using ::testing::Not;

TEST(Utf8DecodeTest, DecodeUtf8Test) {
  size_t mblen = 0;

  {
    EXPECT_EQ(DecodeUtf8("\x01", &mblen), 1);
    EXPECT_EQ(mblen, 1);
  }

  {
    EXPECT_EQ(DecodeUtf8("\x7F", &mblen), 0x7F);
    EXPECT_EQ(mblen, 1);
  }

  {
    EXPECT_EQ(DecodeUtf8("\xC2\x80 ", &mblen), 0x80);
    EXPECT_EQ(mblen, 2);
  }

  {
    EXPECT_EQ(DecodeUtf8("\xDF\xBF ", &mblen), 0x7FF);
    EXPECT_EQ(mblen, 2);
  }

  {
    EXPECT_EQ(DecodeUtf8("\xE0\xA0\x80 ", &mblen), 0x800);
    EXPECT_EQ(mblen, 3);
  }

  {
    EXPECT_EQ(DecodeUtf8("\xF0\x90\x80\x80 ", &mblen), 0x10000);
    EXPECT_EQ(mblen, 4);
  }

  // Invalid UTF8
  {
    EXPECT_EQ(DecodeUtf8("\xF7\xBF\xBF\xBF ", &mblen), kReplacementCharacter);
    EXPECT_EQ(mblen, 1);
  }

  {
    EXPECT_EQ(DecodeUtf8("\xF8\x88\x80\x80\x80 ", &mblen),
              kReplacementCharacter);
    EXPECT_EQ(mblen, 1);
  }

  {
    EXPECT_EQ(DecodeUtf8("\xFC\x84\x80\x80\x80\x80 ", &mblen),
              kReplacementCharacter);
    EXPECT_EQ(mblen, 1);
  }

  {
    const absl::string_view kInvalidData[] = {
        "\xC2",      // must be 2byte.
        "\xE0\xE0",  // must be 3byte.
        "\xFF",      // BOM
        "\xFE"       // BOM
    };

    for (size_t i = 0; i < 4; ++i) {
      EXPECT_EQ(DecodeUtf8(kInvalidData[i], &mblen), kReplacementCharacter);
      EXPECT_FALSE(IsStructurallyValidUtf8(kInvalidData[i]));
      EXPECT_EQ(mblen, 1);
    }
  }

  {
    EXPECT_EQ(DecodeUtf8("\xDF\xDF ", &mblen), kReplacementCharacter);
    EXPECT_EQ(mblen, 1);
  }

  {
    EXPECT_EQ(DecodeUtf8("\xE0\xE0\xE0 ", &mblen), kReplacementCharacter);
    EXPECT_EQ(mblen, 1);
  }

  {
    EXPECT_EQ(DecodeUtf8("\xF0\xF0\xF0\xFF ", &mblen), kReplacementCharacter);
    EXPECT_EQ(mblen, 1);
  }
}

TEST(Utf8DecodeTest, DecodeLastUtf8Test) {
  size_t mblen = 0;

  {
    EXPECT_EQ(DecodeLastUtf8("\x01", &mblen), 1);
    EXPECT_EQ(mblen, 1);
  }

  {
    EXPECT_EQ(DecodeLastUtf8("\x7F", &mblen), 0x7F);
    EXPECT_EQ(mblen, 1);
  }

  {
    EXPECT_EQ(DecodeLastUtf8(" \xC2\x80", &mblen), 0x80);
    EXPECT_EQ(mblen, 2);
  }

  {
    EXPECT_EQ(DecodeLastUtf8(" \xDF\xBF", &mblen), 0x7FF);
    EXPECT_EQ(mblen, 2);
  }

  {
    EXPECT_EQ(DecodeLastUtf8(" \xE0\xA0\x80", &mblen), 0x800);
    EXPECT_EQ(mblen, 3);
  }

  {
    EXPECT_EQ(DecodeLastUtf8(" \xF0\x90\x80\x80", &mblen), 0x10000);
    EXPECT_EQ(mblen, 4);
  }

  // Invalid UTF8
  {
    EXPECT_EQ(DecodeLastUtf8(" \xF7\xBF\xBF\xBF", &mblen),
              kReplacementCharacter);
    EXPECT_EQ(mblen, 1);
  }

  {
    EXPECT_EQ(DecodeLastUtf8(" \xF8\x88\x80\x80\x80", &mblen),
              kReplacementCharacter);
    EXPECT_EQ(mblen, 1);
  }

  {
    EXPECT_EQ(DecodeLastUtf8(" \xFC\x84\x80\x80\x80\x80", &mblen),
              kReplacementCharacter);
    EXPECT_EQ(mblen, 1);
  }

  {
    const absl::string_view kInvalidData[] = {
        "\xC2",      // must be 2byte.
        "\xE0\xE0",  // must be 3byte.
        "\xFF",      // BOM
        "\xFE"       // BOM
    };

    for (size_t i = 0; i < 4; ++i) {
      EXPECT_EQ(DecodeLastUtf8(kInvalidData[i], &mblen), kReplacementCharacter);
      EXPECT_FALSE(IsStructurallyValidUtf8(kInvalidData[i]));
      EXPECT_EQ(mblen, 1);
    }
  }

  {
    EXPECT_EQ(DecodeUtf8("\xDF\xDF ", &mblen), kReplacementCharacter);
    EXPECT_EQ(mblen, 1);
  }

  {
    EXPECT_EQ(DecodeUtf8("\xE0\xE0\xE0 ", &mblen), kReplacementCharacter);
    EXPECT_EQ(mblen, 1);
  }

  {
    EXPECT_EQ(DecodeUtf8("\xF0\xF0\xF0\xFF ", &mblen), kReplacementCharacter);
    EXPECT_EQ(mblen, 1);
  }
}

TEST(Utf8DecodeTest, FirstUtf8CodePointLenTest) {
  EXPECT_EQ(1, FirstUtf8CodePointLen("abc"));
  EXPECT_EQ(3, FirstUtf8CodePointLen("テスト"));
}

TEST(Utf8DecodeTest, UnsafeLastUtf8CodePointStart) {
  EXPECT_EQ(6, UnsafeLastUtf8CodePointStart("これは"));
}

TEST(Utf8DecodeTest, UnsafeLastUtf8CodePoint) {
  EXPECT_EQ(U'は', UnsafeLastUtf8CodePoint("これは"));
}

TEST(Utf8DecodeTest, UnsafeConsumeLastUtf8CodePointSlice) {
  absl::string_view str = "これは";
  EXPECT_EQ(UnsafeConsumeLastUtf8CodePointSlice(&str), "は");
  EXPECT_EQ(str, "これ");
}

TEST(Utf8DecodeTest, IsStructurallyValidUtf8Test) {
  EXPECT_TRUE(IsStructurallyValidUtf8("abcd"));
  EXPECT_TRUE(IsStructurallyValidUtf8(absl::string_view("a\0cd", 4)));  // NUL
  EXPECT_TRUE(IsStructurallyValidUtf8("ab\xc3\x81"));        // 2-byte
  EXPECT_TRUE(IsStructurallyValidUtf8("a\xe3\x81\x81"));     // 3-byte
  EXPECT_TRUE(IsStructurallyValidUtf8("\xf2\x82\x81\x84"));  // 4
  EXPECT_FALSE(IsStructurallyValidUtf8("abc\x80"));
  EXPECT_FALSE(IsStructurallyValidUtf8("abc\xc3"));
  EXPECT_FALSE(IsStructurallyValidUtf8("ab\xe3\x81"));
  EXPECT_FALSE(IsStructurallyValidUtf8("a\xf3\x81\x81"));
  EXPECT_FALSE(IsStructurallyValidUtf8("ab\xc0\x82"));
  EXPECT_FALSE(IsStructurallyValidUtf8("a\xe0\x82\x81"));
  EXPECT_FALSE(IsStructurallyValidUtf8("\xf0\x82\x83\x84"));
  EXPECT_FALSE(IsStructurallyValidUtf8("\xf4\xbd\xbe\xbf"));
  EXPECT_FALSE(IsStructurallyValidUtf8("\xED\xA0\x80"));
  EXPECT_FALSE(IsStructurallyValidUtf8("\xED\xBF\xBF"));
  EXPECT_FALSE(IsStructurallyValidUtf8("\xc0\x81"));
  EXPECT_FALSE(IsStructurallyValidUtf8("\xc1\xbf"));
  EXPECT_FALSE(IsStructurallyValidUtf8("\xe0\x81\x82"));
  EXPECT_FALSE(IsStructurallyValidUtf8("\xe0\x9f\xbf"));
  EXPECT_FALSE(IsStructurallyValidUtf8("\xf0\x80\x81\x82"));
  EXPECT_FALSE(IsStructurallyValidUtf8("\xf0\x83\xbe\xbd"));
}

TEST(Utf8DecodeTest, UnsafeConsumeFirstUtf8CodePoint) {
  absl::string_view input = "これは";
  EXPECT_EQ(U'こ', UnsafeConsumeFirstUtf8CodePoint(&input));
  EXPECT_EQ("れは", input);
}

TEST(Utf8DecodeTest, ConsumeFirstUtf8CodePoint_Invalid) {
  absl::string_view input = "\xC2";  // missing a byte
  EXPECT_THAT(ConsumeFirstUtf8CodePoint(&input), Not(IsOk()));
}

TEST(Utf8DecodeTest, ConsumeLastUtf8CodePoint_OneArg_OK) {
  absl::string_view str = "これは";
  EXPECT_THAT(ConsumeLastUtf8CodePoint(&str), IsOkAndHolds(U'は'));
  EXPECT_EQ(str, "これ");
}

TEST(Utf8DecodeTest, ConsumeLastUtf8CodePoint_OneArg_Invalid) {
  absl::string_view input = "\xC2";  // missing a byte
  EXPECT_THAT(ConsumeLastUtf8CodePoint(&input), Not(IsOk()));
}

TEST(Utf8DecodeTest, ConsumeLastUtf8CodePoint_ThreeArg_OK) {
  absl::string_view str = "これは";
  absl::string_view cp_utf8;
  char32_t cp;
  ABSL_ASSERT_OK(ConsumeLastUtf8CodePoint(&str, &cp_utf8, &cp));
  EXPECT_EQ(cp_utf8, "は");
  EXPECT_EQ(cp, U'は');
  EXPECT_EQ(str, "これ");
}

TEST(Utf8DecodeTest, ConsumeLastUtf8CodePoint_ThreeArg_Invalid) {
  absl::string_view str = "\xC2";  // missing a byte
  absl::string_view cp_utf8;
  char32_t cp;
  EXPECT_THAT(ConsumeLastUtf8CodePoint(&str, &cp_utf8, &cp), Not(IsOk()));
}

TEST(Utf8DecodeTest, Utf8StrLenTest) {
  EXPECT_THAT(Utf8StrLen(""), IsOkAndHolds(Eq(0)));
  EXPECT_THAT(Utf8StrLen("abcd"), IsOkAndHolds(Eq(4)));
  EXPECT_THAT(Utf8StrLen("これは"), IsOkAndHolds(Eq(3)));
  EXPECT_THAT(Utf8StrLen("a\xe3\x81\x81"),
              IsOkAndHolds(Eq(2)));  // 3-byte character
  EXPECT_THAT(Utf8StrLen("abc\x80"), Not(IsOk()));
}

TEST(Utf8DecodeTest, Utf8CodePointSlicesTest) {
  EXPECT_THAT(Utf8CodePointSlices(""), IsOkAndHolds(IsEmpty()));
  EXPECT_THAT(Utf8CodePointSlices("abcd"),
              IsOkAndHolds(ElementsAreArray({"a", "b", "c", "d"})));
  EXPECT_THAT(Utf8CodePointSlices("これは"),
              IsOkAndHolds(ElementsAreArray({"こ", "れ", "は"})));
  EXPECT_THAT(Utf8CodePointSlices("a\xe3\x81\x81"),
              IsOkAndHolds(ElementsAreArray({"a", "\xe3\x81\x81"})));
  EXPECT_THAT(Utf8CodePointSlices("abc\x80"), Not(IsOk()));
}

}  // namespace
}  // namespace subako_nlp
