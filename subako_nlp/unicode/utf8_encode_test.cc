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

#include "subako_nlp/unicode/utf8_encode.h"

#include <cstddef>

#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "subako_nlp/unicode/utf8_decode.h"

namespace subako_nlp {
namespace {

TEST(Utf8EncodeTest, EncodeUtf8Test) {
  char buf[16];
  for (char32_t cp = 1; cp <= kMaxCodePoint; ++cp) {
    if (!IsValidCodePoint(cp)) continue;
    const size_t mblen = UnsafeEncodeUtf8(cp, buf);
    size_t mblen2;
    const char32_t c = DecodeUtf8(absl::string_view(buf, 16), &mblen2);
    EXPECT_EQ(mblen2, mblen);
    EXPECT_EQ(cp, c);
  }

  EXPECT_EQ(1, UnsafeEncodeUtf8(0, buf));
  EXPECT_EQ('\0', buf[0]);

  // non UCS4
  std::size_t mblen;
  EXPECT_FALSE(EncodeUtf8(0x7000000, buf, &mblen));
  EXPECT_EQ(mblen, 3);
  EXPECT_EQ(DecodeUtf8(absl::string_view(buf, 16), &mblen),
            kReplacementCharacter);
  EXPECT_EQ(mblen, 3);

  EXPECT_FALSE(EncodeUtf8(0x8000001, buf, &mblen));
  EXPECT_EQ(mblen, 3);
  EXPECT_EQ(DecodeUtf8(absl::string_view(buf, 16), &mblen),
            kReplacementCharacter);
  EXPECT_EQ(mblen, 3);
}

}  // namespace
}  // namespace subako_nlp
