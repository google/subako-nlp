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

#include "subako_nlp/unicode/icu_edits.h"

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "unicode/edits.h"
#include "unicode/utypes.h"

namespace subako_nlp {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;

TEST(IcuEditsTest, MapForwardAndBackUnchanged) {
  icu::Edits edits;
  edits.addUnchanged(5);
  UErrorCode error_code = U_ZERO_ERROR;
  EXPECT_FALSE(edits.copyErrorTo(error_code));

  auto iter = edits.getFineIterator();
  EXPECT_THAT(MapForward(iter, 0), IsOkAndHolds(0));
  EXPECT_THAT(MapForward(iter, 3), IsOkAndHolds(3));
  EXPECT_THAT(MapForward(iter, 5), IsOkAndHolds(5));

  EXPECT_THAT(MapBack(iter, 0), IsOkAndHolds(0));
  EXPECT_THAT(MapBack(iter, 3), IsOkAndHolds(3));
  EXPECT_THAT(MapBack(iter, 5), IsOkAndHolds(5));
}

TEST(IcuEditsTest, MapForwardAndBackReplaced) {
  // Replace 3 characters with 5 characters, then unchanged 4.
  icu::Edits edits;
  edits.addReplace(3, 5);
  edits.addUnchanged(4);
  UErrorCode error_code = U_ZERO_ERROR;
  EXPECT_FALSE(edits.copyErrorTo(error_code));

  auto iter = edits.getFineIterator();
  EXPECT_THAT(MapForward(iter, 0), IsOkAndHolds(0));
  EXPECT_THAT(MapForward(iter, 1), IsOkAndHolds(5));
  EXPECT_THAT(MapForward(iter, 3), IsOkAndHolds(5));
  EXPECT_THAT(MapForward(iter, 5), IsOkAndHolds(7));

  EXPECT_THAT(MapBack(iter, 0), IsOkAndHolds(0));
  EXPECT_THAT(MapBack(iter, 2), IsOkAndHolds(3));
  EXPECT_THAT(MapBack(iter, 5), IsOkAndHolds(3));
  EXPECT_THAT(MapBack(iter, 7), IsOkAndHolds(5));
}

TEST(IcuEditsTest, MapForwardAndBackInsertionAndDeletion) {
  // Insert 3 characters (replace 0 with 3), unchanged 2, delete 4 (replace 4
  // with 0).
  icu::Edits edits;
  edits.addReplace(0, 3);
  edits.addUnchanged(2);
  edits.addReplace(4, 0);
  UErrorCode error_code = U_ZERO_ERROR;
  EXPECT_FALSE(edits.copyErrorTo(error_code));

  auto iter = edits.getFineIterator();
  // MapForward:
  // Source index 0 is at insertion: maps to 3.
  EXPECT_THAT(MapForward(iter, 0), IsOkAndHolds(3));
  // Unchanged span: src 0..2 maps to dest 3..5.
  EXPECT_THAT(MapForward(iter, 1), IsOkAndHolds(4));
  EXPECT_THAT(MapForward(iter, 2), IsOkAndHolds(5));
  // Deletion span: src 2..6 maps to dest 5.
  EXPECT_THAT(MapForward(iter, 3), IsOkAndHolds(5));
  EXPECT_THAT(MapForward(iter, 6), IsOkAndHolds(5));

  // MapBack:
  // Dest index 0..3 maps back to 0.
  EXPECT_THAT(MapBack(iter, 0), IsOkAndHolds(0));
  EXPECT_THAT(MapBack(iter, 1), IsOkAndHolds(0));
  EXPECT_THAT(MapBack(iter, 3), IsOkAndHolds(0));
  // Unchanged span: dest 3..5 maps to src 0..2.
  EXPECT_THAT(MapBack(iter, 4), IsOkAndHolds(1));
  // Dest index 5 is at the deletion edit (replace 4 with 0), mapping to its end
  // (src 6).
  EXPECT_THAT(MapBack(iter, 5), IsOkAndHolds(6));
}

TEST(IcuEditsTest, AppendEditsBasic) {
  icu::Edits edits1;
  edits1.addUnchanged(3);
  edits1.addReplace(2, 4);

  icu::Edits edits2;
  edits2.addUnchanged(2);

  ABSL_EXPECT_OK(AppendEdits(edits2, edits1));

  auto iter = edits1.getFineIterator();
  EXPECT_THAT(MapForward(iter, 0), IsOkAndHolds(0));
  EXPECT_THAT(MapForward(iter, 3), IsOkAndHolds(3));
  EXPECT_THAT(MapForward(iter, 5), IsOkAndHolds(7));
  EXPECT_THAT(MapForward(iter, 7), IsOkAndHolds(9));

  icu::Edits self_edits;
  self_edits.addReplace(2, 3);
  ABSL_EXPECT_OK(AppendEdits(self_edits, self_edits));
  auto iter_self = self_edits.getFineIterator();
  EXPECT_THAT(MapForward(iter_self, 0), IsOkAndHolds(0));
  EXPECT_THAT(MapForward(iter_self, 2), IsOkAndHolds(3));
  EXPECT_THAT(MapForward(iter_self, 4), IsOkAndHolds(6));
}

TEST(IcuEditsTest, ConcatEditsBasic) {
  icu::Edits edits1;
  edits1.addUnchanged(3);
  edits1.addReplace(2, 4);

  icu::Edits edits2;
  edits2.addUnchanged(2);

  ABSL_ASSERT_OK_AND_ASSIGN(icu::Edits appended, ConcatEdits(edits1, edits2));
  auto iter_appended = appended.getFineIterator();
  EXPECT_THAT(MapForward(iter_appended, 0), IsOkAndHolds(0));
  EXPECT_THAT(MapForward(iter_appended, 3), IsOkAndHolds(3));
  EXPECT_THAT(MapForward(iter_appended, 5), IsOkAndHolds(7));
  EXPECT_THAT(MapForward(iter_appended, 7), IsOkAndHolds(9));
}

TEST(IcuEditsTest, ComposeEditsBasic) {
  icu::Edits f;
  f.addReplace(3, 6);

  icu::Edits g;
  g.addReplace(6, 9);

  ABSL_ASSERT_OK_AND_ASSIGN(icu::Edits h, ComposeEdits(f, g));

  auto iter = h.getFineIterator();
  EXPECT_THAT(MapForward(iter, 0), IsOkAndHolds(0));
  EXPECT_THAT(MapForward(iter, 3), IsOkAndHolds(9));
  EXPECT_THAT(MapBack(iter, 9), IsOkAndHolds(3));

  icu::Edits incompatible;
  incompatible.addReplace(5, 8);
  EXPECT_THAT(ComposeEdits(f, incompatible),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(IcuEditsTest, EditsDebugStringBasic) {
  icu::Edits empty;
  EXPECT_EQ(EditsDebugString(empty), "{icu::Edits:}");

  icu::Edits preserved;
  preserved.addUnchanged(5);
  EXPECT_EQ(EditsDebugString(preserved), "{icu::Edits: =5}");

  icu::Edits replaced;
  replaced.addReplace(3, 5);
  replaced.addUnchanged(4);
  EXPECT_EQ(EditsDebugString(replaced), "{icu::Edits: 3->5 =4}");

  icu::Edits mixed;
  mixed.addReplace(0, 3);
  mixed.addUnchanged(2);
  mixed.addReplace(4, 0);
  EXPECT_EQ(EditsDebugString(mixed), "{icu::Edits: +3 =2 -4}");
}

}  // namespace
}  // namespace subako_nlp
