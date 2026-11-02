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

#include "subako_nlp/debug/table.h"

#include "absl/status/status_matchers.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"

namespace subako_nlp {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::testing::Eq;
using ::testing::IsEmpty;
using ::testing::Not;

TEST(Table, Empty1) { EXPECT_THAT(AsTable({}), IsOkAndHolds(IsEmpty())); }

TEST(Table, Empty2) {
  EXPECT_THAT(AsTable({{}}), IsOkAndHolds(IsEmpty()));
}

TEST(Table, SingleCell) {
  EXPECT_THAT(AsTable({{"Hello!"}}), IsOkAndHolds("Hello!"));
}

TEST(Table, MismatchedRows) {
  EXPECT_THAT(
      AsTable(
          {{"First row"}, {"Second row"}, {"Third row", "Has an extra cell"}}),
      Not(IsOk()));
}

TEST(Table, TooManyHeaders) {
  EXPECT_THAT(AsTable({{"First row"}, {"Second row"}, {"Third row"}},
                      /*headers=*/{"One", "Two"}),
              Not(IsOk()));
}

TEST(Table, NotEnoughHeaders) {
  EXPECT_THAT(AsTable({{"First", "row"}, {"Second", "row"}, {"Third", "row"}},
                      /*headers=*/{"Header"}),
              Not(IsOk()));
}

TEST(Table, OnlyHeaders) {
  EXPECT_THAT(AsTable({}, {"One", "Two"}), IsOkAndHolds("One  Two"));
}

TEST(Table, Ascii) {
  EXPECT_THAT(AsTable({{"Column 1", "Column 2"}, {"1.5", "2"}}),
              IsOkAndHolds("Column 1  Column 2\n"
                           "     1.5         2"));
}

TEST(Table, OneBigCell) {
  EXPECT_THAT(AsTable({{"A", "B", "C"},
                       {"1", "1", "1"},
                       {"2", "2", "2"},
                       {"3", "3", "3"},
                       {"4", "Surprise crazy long content !!!!!!!", "4"},
                       {"5", "5", "5"}}),
              IsOkAndHolds("A                                    B  C\n"
                           "1                                    1  1\n"
                           "2                                    2  2\n"
                           "3                                    3  3\n"
                           "4  Surprise crazy long content !!!!!!!  4\n"
                           "5                                    5  5"));
}

// Verify that column width are computed by codepoint. A single multi-byte
// character is treated as such.
TEST(Table, MultiByte) {
  EXPECT_THAT(AsTable({{"A", "B", "C"},
                       {"ε", "1", "1"},
                       {"2", "2", "2"},
                       {"3", "3", "3"},
                       {"4", "4", "4"},
                       {"5", "5", "5"}}),
              IsOkAndHolds("A  B  C\n"
                           "ε  1  1\n"
                           "2  2  2\n"
                           "3  3  3\n"
                           "4  4  4\n"
                           "5  5  5"));
}

// Fullwidth characters get treated a 2 regular characters in order to line
// everything up correctly.
TEST(Table, Fullwidth) {
  EXPECT_THAT(AsTable({{"A", "B", "C"},
                       {"🏺", "1", "1"},
                       {"2", "2", "2"},
                       {"3", "3", "3"},
                       {"4", "4", "4"},
                       {"5", "5", "5"}}),
              IsOkAndHolds(" A  B  C\n"
                           "🏺  1  1\n"
                           " 2  2  2\n"
                           " 3  3  3\n"
                           " 4  4  4\n"
                           " 5  5  5"));
}

// We can't really get combining characters right because we don't know how they
// will ultimately render, but here's an aspirational test.
TEST(Table, DISABLED_CombiningCharacters) {
  EXPECT_THAT(AsTable({{"A", "B", "C"},
                       {"🤙🏾", "1", "1"},
                       {"2", "2", "2"},
                       {"3", "3", "3"},
                       {"4", "4", "4"},
                       {"5", "5", "5"}}),
              IsOkAndHolds(" A  B  C\n"
                           "🤙🏾  1  1\n"
                           " 2  2  2\n"
                           " 3  3  3\n"
                           " 4  4  4\n"
                           " 5  5  5"));
}

TEST(Table, CenteredHeaders) {
  EXPECT_THAT(AsTable({{"Some nice content", "Even more"},
                       {"Another row", "Full of stuff"}},
                      /*headers=*/{"A", "B"}),
              IsOkAndHolds("        A                B      \n"
                           "Some nice content      Even more\n"
                           "      Another row  Full of stuff"));
}

// Check that if an extra space is needed to correctly center the headers,
// it's correspondingly added to all rows.
TEST(Table, AdjustedCenteredHeaders) {
  EXPECT_THAT(AsTable({{"Some nice content", "Even more"},
                       {"Another row", "Full of stuff"}},
                      /*headers=*/{"A!", "B!"}),
              IsOkAndHolds("        A!                B!      \n"
                           " Some nice content       Even more\n"
                           "       Another row   Full of stuff"));
}

TEST(TableBuilder, EmptyBuilder) {
  EXPECT_THAT(TableBuilder().Build(), Eq(AsTable({})));
}

TEST(TableBuilder, RowsOnly) {
  TableBuilder builder;
  builder.AddRow({"A", "B", "C"});
  builder.AddRow({"1", "2", "3"});

  EXPECT_THAT(builder.Build(), Eq(AsTable({{"A", "B", "C"}, {"1", "2", "3"}})));
}

TEST(TableBuilder, HeadersOnly) {
  TableBuilder builder;
  builder.SetHeaders({"X", "Y", "Z"});

  EXPECT_THAT(builder.Build(), Eq(AsTable({}, {"X", "Y", "Z"})));
}

TEST(TableBuilder, RowsAndHeaders) {
  TableBuilder builder;
  builder.SetHeaders({"X", "Y", "Z"});
  builder.AddRow({"A", "B", "C"});
  builder.AddRow({"1", "2", "3"});

  EXPECT_THAT(builder.Build(),
              Eq(AsTable({{"A", "B", "C"}, {"1", "2", "3"}}, {"X", "Y", "Z"})));
}

}  // namespace
}  // namespace subako_nlp
