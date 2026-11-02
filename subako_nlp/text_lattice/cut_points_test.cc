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

#include "subako_nlp/text_lattice/cut_points.h"

#include <iterator>

#include "absl/status/status_matchers.h"
#include "benchmark/benchmark.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/text_lattice/text_lattice.h"
#include "subako_nlp/text_lattice/text_lattice_node.h"

namespace subako_nlp {
namespace {

using ::testing::ElementsAre;

class Node : public TextLatticeNodeWithPrevConstraints<> {
 public:
  void Clear() { TextLatticeNodeWithPrevConstraints<>::Clear(); }
};

class Lattice : public TextLatticeWithPrevConstraints<Lattice, Node> {};

static_assert(std::forward_iterator<CutPointsIterator<Lattice>>);

TEST(FindCutPoints, NoOverlapTest1) {
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("abc"));
  lattice.Insert(0, 1);
  lattice.Insert(1, 2);
  lattice.Insert(2, 3);
  EXPECT_THAT(FindCutPoints(lattice), ElementsAre(0, 1, 2, 3));
}

TEST(FindCutPoints, NoOverlapTest2) {
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("abc"));
  lattice.Insert(0, 2);
  lattice.Insert(2, 3);
  EXPECT_THAT(FindCutPoints(lattice), ElementsAre(0, 2, 3));
}

TEST(FindCutPoints, NoOverlapTest3) {
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("abcdef"));
  lattice.Insert(0, 2);
  lattice.Insert(2, 6);
  EXPECT_THAT(FindCutPoints(lattice), ElementsAre(0, 2, 6));
}

TEST(FindCutPoints, OverlapTest1) {
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("abc"));
  lattice.Insert(0, 1);
  lattice.Insert(1, 2);
  lattice.Insert(0, 2);
  lattice.Insert(2, 3);
  EXPECT_THAT(FindCutPoints(lattice), ElementsAre(0, 2, 3));
}

TEST(FindCutPoints, OverlapTest2) {
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("I.don't"));
  lattice.Insert(0, 1);  // I
  lattice.Insert(0, 2);  // I.
  lattice.Insert(1, 2);  // .
  lattice.Insert(1, 5);  // .don
  lattice.Insert(2, 5);  // don
  lattice.Insert(2, 7);  // don't
  lattice.Insert(5, 6);  // '
  lattice.Insert(6, 7);  // t
  EXPECT_THAT(FindCutPoints(lattice), ElementsAre(0, 7));
}

TEST(FindCutPoints, EmptyLatticeTest) {
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText(""));
  EXPECT_THAT(FindCutPoints(lattice), ElementsAre(0));
}

TEST(FindCutPoints, NotFullyConnectedTest1) {
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("abc"));
  lattice.Insert(0, 1);
  lattice.Insert(1, 2);
  lattice.Insert(2, 3);
  lattice.add_constraint(lattice.Insert(0, 1), lattice.Insert(1, 2));
  EXPECT_THAT(FindCutPoints(lattice), ElementsAre(0, 2, 3));
}

TEST(FindCutPoints, NotFullyConnectedTest2) {
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("1 本"));
  lattice.Insert(0, 1);
  lattice.Insert(0, 1);
  auto* a = lattice.Insert(0, 1);
  lattice.Insert(1, 3);
  auto* c = lattice.Insert(1, 3);
  lattice.add_constraint(a, c);
  EXPECT_THAT(FindCutPoints(lattice), ElementsAre(0, 3));
}

TEST(FindCutPoints, NotFullyConnectedTest3) {
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("1 本"));
  auto* a = lattice.Insert(0, 1);
  lattice.Insert(0, 1);
  auto* b = lattice.Insert(1, 2);
  lattice.Insert(1, 2);
  auto* c = lattice.Insert(2, 3);
  lattice.add_constraint(a, b);
  lattice.add_constraint(b, c);
  EXPECT_THAT(FindCutPoints(lattice), ElementsAre(0, 3));
}

void BM_FindCutPoints(benchmark::State& state) {
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText(
      "西阿倉川アイナシ自生地は、三重県四日市市西阿倉川にある"));
  for (int i = 0; i < 5; ++i) lattice.Insert(0, 1);
  for (int i = 0; i < 3; ++i) lattice.Insert(1, 2);
  for (int i = 0; i < 3; ++i) lattice.Insert(2, 3);
  lattice.Insert(2, 4);
  for (int i = 0; i < 3; ++i) lattice.Insert(3, 4);
  lattice.Insert(4, 5);
  lattice.Insert(4, 6);
  lattice.Insert(4, 7);
  lattice.Insert(5, 6);
  lattice.Insert(5, 7);
  lattice.Insert(6, 7);
  lattice.Insert(6, 8);
  lattice.Insert(7, 8);
  lattice.Insert(8, 9);
  lattice.Insert(8, 10);
  for (int i = 0; i < 9; ++i) lattice.Insert(9, 10);
  for (int i = 0; i < 3; ++i) lattice.Insert(9, 11);
  for (int i = 0; i < 2; ++i) lattice.Insert(10, 11);
  for (int i = 0; i < 2; ++i) lattice.Insert(11, 12);
  for (int i = 0; i < 4; ++i) lattice.Insert(12, 13);
  for (int i = 0; i < 6; ++i) lattice.Insert(13, 14);
  lattice.Insert(13, 15);
  for (int i = 0; i < 9; ++i) lattice.Insert(14, 15);
  for (int i = 0; i < 2; ++i) lattice.Insert(15, 16);
  for (int i = 0; i < 4; ++i) lattice.Insert(16, 17);
  lattice.Insert(16, 18);
  lattice.Insert(16, 19);
  for (int i = 0; i < 9; ++i) lattice.Insert(17, 18);
  for (int i = 0; i < 3; ++i) lattice.Insert(18, 19);
  for (int i = 0; i < 3; ++i) lattice.Insert(19, 20);
  for (int i = 0; i < 5; ++i) lattice.Insert(20, 21);
  for (int i = 0; i < 3; ++i) lattice.Insert(21, 22);
  for (int i = 0; i < 3; ++i) lattice.Insert(22, 23);
  lattice.Insert(22, 24);
  for (int i = 0; i < 3; ++i) lattice.Insert(23, 24);
  lattice.Insert(24, 25);
  for (int i = 0; i < 3; ++i) lattice.Insert(1, 2);
  for (int i = 0; i < 3; ++i) lattice.Insert(2, 3);
  lattice.Insert(2, 4);
  for (int i = 0; i < 3; ++i) lattice.Insert(3, 4);
  lattice.Insert(4, 5);
  lattice.Insert(4, 6);
  lattice.Insert(4, 7);
  lattice.Insert(5, 6);
  lattice.Insert(5, 7);
  lattice.Insert(6, 7);
  lattice.Insert(6, 8);
  lattice.Insert(7, 8);
  lattice.Insert(8, 9);
  lattice.Insert(8, 10);
  for (int i = 0; i < 9; ++i) lattice.Insert(9, 10);
  for (int i = 0; i < 3; ++i) lattice.Insert(9, 11);
  for (int i = 0; i < 2; ++i) lattice.Insert(10, 11);
  for (int i = 0; i < 2; ++i) lattice.Insert(11, 12);
  for (int i = 0; i < 4; ++i) lattice.Insert(12, 13);
  for (int i = 0; i < 6; ++i) lattice.Insert(13, 14);
  lattice.Insert(13, 15);
  for (int i = 0; i < 9; ++i) lattice.Insert(14, 15);
  for (int i = 0; i < 2; ++i) lattice.Insert(15, 16);
  for (int i = 0; i < 4; ++i) lattice.Insert(16, 17);
  lattice.Insert(16, 18);
  lattice.Insert(16, 19);
  for (int i = 0; i < 9; ++i) lattice.Insert(17, 18);
  for (int i = 0; i < 3; ++i) lattice.Insert(18, 19);
  for (int i = 0; i < 3; ++i) lattice.Insert(19, 20);
  for (int i = 0; i < 5; ++i) lattice.Insert(20, 21);
  for (int i = 0; i < 3; ++i) lattice.Insert(21, 22);
  for (int i = 0; i < 3; ++i) lattice.Insert(22, 23);
  lattice.Insert(22, 24);
  for (int i = 0; i < 3; ++i) lattice.Insert(23, 24);
  lattice.Insert(24, 25);
  lattice.Insert(24, 26);
  lattice.Insert(25, 26);
  lattice.Insert(25, 27);
  lattice.Insert(26, 27);

  for (auto _ : state) {
    auto cut_points = FindCutPoints(lattice);
    benchmark::DoNotOptimize(cut_points);
  }
}

BENCHMARK(BM_FindCutPoints);

}  // namespace
}  // namespace subako_nlp
