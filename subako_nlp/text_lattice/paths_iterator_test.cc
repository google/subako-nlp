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

#include "subako_nlp/text_lattice/paths_iterator.h"

#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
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

struct TestNode : public TextLatticeNode {
  std::string id;
  std::string DebugString() const { return id; }
};

class Lattice : public TextLattice<Lattice, TestNode> {};

static_assert(std::random_access_iterator<TextLatticePath<Lattice>::iterator>);
static_assert(std::forward_iterator<TextLatticePathsIterator<Lattice>>);

std::vector<absl::string_view> Collect(const TextLatticePath<Lattice>& path) {
  std::vector<absl::string_view> result;
  for (const auto& node : path) result.push_back(node.id);
  return result;
}

std::vector<std::vector<absl::string_view>> Collect(
    const TextLatticePathsRange<Lattice>& range) {
  std::vector<std::vector<absl::string_view>> result;
  for (const auto& path : range) result.push_back(Collect(path));
  return result;
}

TEST(TextLatticePathIteratorTest, BasicTest) {
  //  0  1  2  3  4  5
  // ( x  )(     y    )
  // (A)(   B   )(C)(z)
  // (     D    )(E)
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("012345"));
  lattice.Insert(0, 2)->id = "x";
  lattice.Insert(2, 6)->id = "y";
  lattice.Insert(5, 6)->id = "z";
  lattice.Insert(0, 1)->id = "A";
  lattice.Insert(1, 4)->id = "B";
  lattice.Insert(4, 5)->id = "C";
  lattice.Insert(0, 4)->id = "D";
  lattice.Insert(4, 5)->id = "E";

  EXPECT_THAT(
      Collect(TextLatticePathsRange(lattice)),
      ElementsAre(ElementsAre("x", "y"), ElementsAre("A", "B", "C", "z"),
                  ElementsAre("A", "B", "E", "z"), ElementsAre("D", "C", "z"),
                  ElementsAre("D", "E", "z")));
  EXPECT_FALSE(TextLatticePathsRange(lattice).empty());
  EXPECT_EQ(TextLatticePathsRange(lattice).size(), 5);

  EXPECT_THAT(
      Collect(TextLatticePathsRange(lattice, /*begin=*/0, /*end=*/5)),
      ElementsAre(ElementsAre("A", "B", "C"), ElementsAre("A", "B", "E"),
                  ElementsAre("D", "C"), ElementsAre("D", "E")));

  EXPECT_THAT(Collect(TextLatticePathsRange(lattice, /*begin=*/1, /*end=*/3)),
              IsEmpty());

  EXPECT_THAT(Collect(TextLatticePathsRange(lattice, /*begin=*/1, /*end=*/1)),
              IsEmpty());

  TextLatticePathsRange paths{lattice, /*begin=*/0, /*end=*/5};
  TextLatticePathsIterator<Lattice> first = paths.begin();
  TextLatticePathsIterator<Lattice> second = first;
  ++second;
  EXPECT_EQ(first, first);
  EXPECT_NE(first, second);
}

TEST(TextLatticePathIteratorTest, BasicTestOrderedByLength) {
  //  0  1  2  3  4  5
  // ( x  )(     y    )
  // (A)(   B   )(C)(z)
  // (     D    )(E)
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("012345"));
  lattice.Insert(0, 2)->id = "x";
  lattice.Insert(2, 6)->id = "y";
  lattice.Insert(5, 6)->id = "z";
  lattice.Insert(0, 1)->id = "A";
  lattice.Insert(1, 4)->id = "B";
  lattice.Insert(4, 5)->id = "C";
  lattice.Insert(0, 4)->id = "D";
  lattice.Insert(4, 5)->id = "E";

  EXPECT_THAT(
      Collect(TextLatticePathsRange(
          lattice, TextLatticePathOrdering::kFromShortestToLongest)),
      ElementsAre(ElementsAre("x", "y"), ElementsAre("D", "C", "z"),
                  ElementsAre("D", "E", "z"), ElementsAre("A", "B", "C", "z"),
                  ElementsAre("A", "B", "E", "z")));
  EXPECT_FALSE(TextLatticePathsRange(lattice).empty());
  EXPECT_EQ(TextLatticePathsRange(lattice).size(), 5);

  EXPECT_THAT(
      Collect(TextLatticePathsRange(
          lattice, /*begin=*/0, /*end=*/5,
          /*path_ordering=*/TextLatticePathOrdering::kFromShortestToLongest)),
      ElementsAre(ElementsAre("D", "C"), ElementsAre("D", "E"),
                  ElementsAre("A", "B", "C"), ElementsAre("A", "B", "E")));

  TextLatticePathsRange paths{lattice, 0, 5,
                              TextLatticePathOrdering::kFromShortestToLongest};
  TextLatticePathsIterator<Lattice> first = paths.begin();
  TextLatticePathsIterator<Lattice> second = first;
  ++second;
  EXPECT_EQ(first, first);
  EXPECT_NE(first, second);
}

TEST(TextLatticePathIteratorTest, Increment) {
  //  0  1  2  3  4  5
  // ( x  )(     y    )
  // (A)(   B   )(C)(z)
  // (     D    )(E)
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("012345"));
  lattice.Insert(0, 2)->id = "x";
  lattice.Insert(2, 6)->id = "y";
  lattice.Insert(5, 6)->id = "z";
  lattice.Insert(0, 1)->id = "A";
  lattice.Insert(1, 4)->id = "B";
  lattice.Insert(4, 5)->id = "C";
  lattice.Insert(0, 4)->id = "D";
  lattice.Insert(4, 5)->id = "E";

  const auto range = TextLatticePathsRange(lattice);
  auto it = range.begin();
  EXPECT_THAT(Collect(*it), ElementsAre("x", "y"));
  ++it;
  EXPECT_THAT(Collect(*it), ElementsAre("A", "B", "C", "z"));
  it++;
  EXPECT_THAT(Collect(*it), ElementsAre("A", "B", "E", "z"));
}

TEST(TextLatticePathIteratorTest, IncrementOrderedByLength) {
  //  0  1  2  3  4  5
  // ( x  )(     y    )
  // (A)(   B   )(C)(z)
  // (     D    )(E)
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("012345"));
  lattice.Insert(0, 2)->id = "x";
  lattice.Insert(2, 6)->id = "y";
  lattice.Insert(5, 6)->id = "z";
  lattice.Insert(0, 1)->id = "A";
  lattice.Insert(1, 4)->id = "B";
  lattice.Insert(4, 5)->id = "C";
  lattice.Insert(0, 4)->id = "D";
  lattice.Insert(4, 5)->id = "E";

  const auto range = TextLatticePathsRange(
      lattice, TextLatticePathOrdering::kFromShortestToLongest);
  auto it = range.begin();
  EXPECT_THAT(Collect(*it), ElementsAre("x", "y"));
  EXPECT_THAT(Collect(*++it), ElementsAre("D", "C", "z"));
  it++;
  EXPECT_THAT(Collect(*it), ElementsAre("D", "E", "z"));
}

TEST(TextLatticePathIteratorTest, TextLatticePathOperators) {
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("01"));
  lattice.Insert(0, 1)->id = "A";
  lattice.Insert(1, 2)->id = "B";
  const auto range = TextLatticePathsRange(lattice);
  TextLatticePathsIterator<Lattice> it = range.begin();
  EXPECT_EQ(*it, *range.begin());
  ++it;
  EXPECT_NE(*it, *range.begin());
}

TEST(TextLatticePathIteratorTest, PathRandomAccess) {
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("01"));
  lattice.Insert(0, 1)->id = "A";
  lattice.Insert(1, 2)->id = "B";
  const auto range = TextLatticePathsRange(lattice);
  const auto range_it = range.begin();
  TextLatticePath<Lattice>::iterator it = range_it->begin();
  EXPECT_EQ((it + 1)->id, it[1].id);
  EXPECT_NE((it + 1), it);

  EXPECT_EQ(it->id, "A");
  ++it;
  EXPECT_EQ(it->id, "B");
  --it;
  EXPECT_EQ(it->id, "A");
  it++;
  EXPECT_EQ(it->id, "B");
  it--;
  EXPECT_EQ(it->id, "A");
  it += 1;
  EXPECT_EQ(it->id, "B");
  it -= 1;
  EXPECT_EQ(it->id, "A");
}

TEST(TextLatticePathIteratorTest, PathDebugString) {
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("01"));
  lattice.Insert(0, 1)->id = "A";
  lattice.Insert(1, 2)->id = "B";
  std::ostringstream os;
  os << *TextLatticePathsRange(lattice).begin();
  EXPECT_EQ(os.str(), "A → B");
}

}  // namespace
}  // namespace subako_nlp
