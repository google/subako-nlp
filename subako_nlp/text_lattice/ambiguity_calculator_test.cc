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

#include "subako_nlp/text_lattice/ambiguity_calculator.h"

#include <iterator>

#include "absl/status/status_matchers.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/text_lattice/text_lattice.h"
#include "subako_nlp/text_lattice/text_lattice_node.h"

namespace subako_nlp {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::Pair;

class Lattice : public TextLattice<Lattice, TextLatticeNode> {};

static_assert(std::forward_iterator<AmbiguousSpansIterator<Lattice>>);

TEST(Ambiguity, Empty) {
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("AB"));

  EXPECT_THAT(Ambiguity(lattice), ElementsAre(0, 0));
  EXPECT_THAT(AmbiguousSpans(lattice), IsEmpty());
}

TEST(Ambiguity, Unambiguous) {
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("AB"));
  lattice.Insert(0, 1);  // A
  lattice.Insert(1, 2);  // B

  EXPECT_THAT(Ambiguity(lattice), ElementsAre(1, 1));
  EXPECT_THAT(AmbiguousSpans(lattice), IsEmpty());
}

TEST(Ambiguity, SlightlyAmbiguous) {
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("AB"));
  lattice.Insert(0, 1);  // A
  lattice.Insert(1, 2);  // B1
  lattice.Insert(1, 2);  // B2

  EXPECT_THAT(Ambiguity(lattice), ElementsAre(1, 2));
  EXPECT_THAT(AmbiguousSpans(lattice), ElementsAre(Pair(1, 2)));
}

TEST(Ambiguity, OverlappingAmbiguity) {
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("ABC"));
  lattice.Insert(0, 1);  // A
  lattice.Insert(1, 2);  // B
  lattice.Insert(1, 3);  // BC
  lattice.Insert(2, 3);  // C

  EXPECT_THAT(Ambiguity(lattice), ElementsAre(1, 2, 2));
  EXPECT_THAT(AmbiguousSpans(lattice), ElementsAre(Pair(1, 3)));
}

TEST(Ambiguity, InternalAmbiguity) {
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("ABC"));
  lattice.Insert(0, 1);  // A
  lattice.Insert(1, 2);  // B1
  lattice.Insert(1, 2);  // B2
  lattice.Insert(2, 3);  // C

  EXPECT_THAT(Ambiguity(lattice), ElementsAre(1, 2, 1));
  EXPECT_THAT(AmbiguousSpans(lattice), ElementsAre(Pair(1, 2)));
}

TEST(Ambiguity, InvalidNode) {
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("ABC"));
  lattice.Insert(0, 2);  // AB
  lattice.Insert(1, 3);  // BC -- this node is unreachable
  lattice.Insert(2, 3);  // C

  EXPECT_THAT(Ambiguity(lattice), ElementsAre(1, 1, 1));
  EXPECT_THAT(AmbiguousSpans(lattice), IsEmpty());
}

TEST(Ambiguity, SausageAmbiguity) {
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("AB"));
  lattice.Insert(0, 1);  // A1
  lattice.Insert(0, 1);  // A2
  lattice.Insert(1, 2);  // B1
  lattice.Insert(1, 2);  // B2

  EXPECT_THAT(Ambiguity(lattice), ElementsAre(2, 2));
  EXPECT_THAT(AmbiguousSpans(lattice), ElementsAre(Pair(0, 1), Pair(1, 2)));
}

TEST(Ambiguity, TangledAmbiguity) {
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("AB"));
  lattice.Insert(0, 1);  // A
  lattice.Insert(1, 2);  // B
  lattice.Insert(0, 2);  // AB

  EXPECT_THAT(Ambiguity(lattice), ElementsAre(2, 2));
  EXPECT_THAT(AmbiguousSpans(lattice), ElementsAre(Pair(0, 2)));
}

TEST(FindCutPoints, AmbiguousWithUnreachable) {
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("ABCD"));
  lattice.Insert(0, 2);  // AB
  lattice.Insert(2, 4);  // CD
  lattice.Insert(1, 3);  // BC (unreachable)
  lattice.Insert(2, 4);  // CD
  EXPECT_THAT(AmbiguousSpans(lattice), ElementsAre(Pair(2, 4)));
}

TEST(FindCutPoints, UnambiguousWithDisconnected) {
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("ABC"));
  lattice.Insert(0, 3);
  lattice.Insert(0, 1);  // Not connected to the end node.
  EXPECT_THAT(AmbiguousSpans(lattice), IsEmpty());
}

TEST(Ambiguity, NoUncoveredSpans) {
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("ABC"));
  lattice.Insert(0, 2);  // A
  lattice.Insert(1, 3);  // BC

  EXPECT_THAT(UncoveredSpans(lattice), IsEmpty());
}

TEST(Ambiguity, SingleUncoveredSpan) {
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("ABC"));
  lattice.Insert(0, 1);  // A
  lattice.Insert(2, 3);  // C

  EXPECT_THAT(UncoveredSpans(lattice), ElementsAre(Pair(1, 2)));
}

TEST(Ambiguity, UncoveredSpanAtBeginning) {
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("ABC"));
  lattice.Insert(1, 2);  // B
  lattice.Insert(2, 3);  // C

  EXPECT_THAT(UncoveredSpans(lattice), ElementsAre(Pair(0, 1)));
}

TEST(Ambiguity, UncoveredSpanAtEnd) {
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("ABC"));
  lattice.Insert(0, 1);  // A
  lattice.Insert(1, 2);  // B

  EXPECT_THAT(UncoveredSpans(lattice), ElementsAre(Pair(2, 3)));
}

}  // namespace
}  // namespace subako_nlp
