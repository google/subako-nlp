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

#include "subako_nlp/text_lattice/nodes_iterator.h"

#include <initializer_list>
#include <iterator>
#include <string>
#include <vector>

#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "gloop/util/gtl/iterator_range.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/text_lattice/nodes_array_iterator.h"
#include "subako_nlp/text_lattice/text_lattice_node.h"

namespace subako_nlp {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;

struct TestNode : public TextLatticeNode {
  explicit TestNode(absl::string_view id) : TextLatticeNode("", 0, 0), id(id) {}
  std::string id;
};

static_assert(std::bidirectional_iterator<TextLatticeNodesIterator<TestNode>>);

std::vector<std::vector<TextLatticeNode*>> MakeNodes(
    std::initializer_list<std::initializer_list<TestNode*>> input) {
  std::vector<std::vector<TextLatticeNode*>> result;
  result.reserve(input.size());
  for (const std::initializer_list<TestNode*>& nodes : input) {
    std::vector<TextLatticeNode*>& result_nodes = result.emplace_back();
    result_nodes.reserve(nodes.size());
    for (TestNode* node : nodes) {
      result_nodes.push_back(static_cast<TextLatticeNode*>(node));
    }
  }
  return result;
}

gtl::iterator_range<TextLatticeNodesArrayIterator<TestNode>> ToSpan(
    const std::vector<std::vector<TextLatticeNode*>>& nodes) {
  return {TextLatticeNodesArrayIterator<TestNode>{nodes.data()},
          TextLatticeNodesArrayIterator<TestNode>{nodes.data() + nodes.size()}};
}

template <typename Range>
std::vector<absl::string_view> Collect(const Range& range) {
  std::vector<absl::string_view> result;
  for (const auto& node : range) result.push_back(node.id);
  return result;
}

TEST(TextLatticeNodesIteratorTest, ForwardIterator) {
  TestNode a{"a"}, b{"b"}, c{"c"}, d{"d"}, e{"e"}, f{"f"};
  std::vector<std::vector<TextLatticeNode*>> nodes =
      MakeNodes({{}, {&a, &b}, {&c, &d, &e}, {}, {&f}, {}});
  EXPECT_THAT(Collect(TextLatticeNodesRange(ToSpan(nodes))),
              ElementsAre("a", "b", "c", "d", "e", "f"));
  EXPECT_EQ(TextLatticeNodesRange(ToSpan(nodes)).size(), 6);
  EXPECT_THAT(
      Collect(TextLatticeNodesRange(ToSpan(nodes), /*skip_first=*/true)),
      ElementsAre("b", "c", "d", "e", "f"));
  EXPECT_EQ(TextLatticeNodesRange(ToSpan(nodes), /*skip_first=*/true).size(),
            5);
}

TEST(TextLatticeNodesIteratorTest, ReverseIterator) {
  TestNode a{"a"}, b{"b"}, c{"c"}, d{"d"}, e{"e"}, f{"f"};
  std::vector<std::vector<TextLatticeNode*>> nodes =
      MakeNodes({{}, {&a, &b}, {&c, &d, &e}, {}, {&f}, {}});
  EXPECT_THAT(Collect(ReverseTextLatticeNodesRange(ToSpan(nodes))),
              ElementsAre("f", "e", "d", "c", "b", "a"));
  EXPECT_EQ(ReverseTextLatticeNodesRange(ToSpan(nodes)).size(), 6);
  EXPECT_FALSE(ReverseTextLatticeNodesRange(ToSpan(nodes)).empty());

  EXPECT_THAT(
      Collect(ReverseTextLatticeNodesRange(ToSpan(nodes), /*skip_last=*/true)),
      ElementsAre("f", "e", "d", "c", "b"));
  EXPECT_EQ(
      ReverseTextLatticeNodesRange(ToSpan(nodes), /*skip_last=*/true).size(),
      5);
}

TEST(TextLatticeNodesIteratorTest, IncrementDecrement) {
  TestNode a{"a"}, b{"b"}, c{"c"}, d{"d"}, e{"e"}, f{"f"};
  std::vector<std::vector<TextLatticeNode*>> nodes =
      MakeNodes({{}, {&a, &b}, {&c, &d, &e}, {}, {&f}, {}});
  const auto range = TextLatticeNodesRange(ToSpan(nodes));
  auto it = range.begin();
  EXPECT_EQ(it->id, "a");
  it++;
  EXPECT_EQ(it->id, "b");
  it--;
  EXPECT_EQ(it->id, "a");
  ++it;
  EXPECT_EQ(it->id, "b");
  --it;
  EXPECT_EQ(it->id, "a");
}

TEST(TextLatticeNodesIteratorTest, EmptySpan) {
  std::vector<std::vector<TextLatticeNode*>> nodes;
  EXPECT_THAT(TextLatticeNodesRange(ToSpan(nodes)), IsEmpty());
  EXPECT_THAT(Collect(TextLatticeNodesRange(ToSpan(nodes))), IsEmpty());
  EXPECT_THAT(
      Collect(TextLatticeNodesRange(ToSpan(nodes), /*skip_first=*/true)),
      IsEmpty());
}

TEST(TextLatticeNodesIteratorTest, EmptyNodes) {
  std::vector<std::vector<TextLatticeNode*>> nodes = MakeNodes({{}, {}, {}});
  EXPECT_THAT(TextLatticeNodesRange(ToSpan(nodes)), IsEmpty());
  EXPECT_THAT(Collect(TextLatticeNodesRange(ToSpan(nodes))), IsEmpty());
  EXPECT_THAT(
      Collect(TextLatticeNodesRange(ToSpan(nodes), /*skip_first=*/true)),
      IsEmpty());
  EXPECT_THAT(Collect(ReverseTextLatticeNodesRange(ToSpan(nodes))), IsEmpty());
  EXPECT_THAT(
      Collect(ReverseTextLatticeNodesRange(ToSpan(nodes), /*skip_last=*/true)),
      IsEmpty());
}

TEST(TextLatticeNodesIteratorTest, EmptyAfterSkipFirst) {
  TestNode a{"a"};
  std::vector<std::vector<TextLatticeNode*>> nodes = MakeNodes({{&a}});
  EXPECT_THAT(
      Collect(TextLatticeNodesRange(ToSpan(nodes), /*skip_first=*/true)),
      IsEmpty());
  EXPECT_THAT(
      Collect(ReverseTextLatticeNodesRange(ToSpan(nodes), /*skip_last=*/true)),
      IsEmpty());
}

}  // namespace
}  // namespace subako_nlp
