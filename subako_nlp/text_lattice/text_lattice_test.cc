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

#include "subako_nlp/text_lattice/text_lattice.h"

#include <ostream>
#include <string>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/text_lattice/text_lattice_node.h"

namespace subako_nlp {
namespace {

using ::testing::ElementsAre;

struct TestNode : public TextLatticeNode {
  absl::string_view id;

  void Clear() { TextLatticeNode::Clear(); }

  std::string DebugString() const {
    std::string result;
    if (!id.empty()) absl::StrAppend(&result, id, ": ");
    absl::StrAppend(&result, TextLatticeNode::DebugString());
    return result;
  }
};

class TestNodeWithPrevConstraints
    : public TextLatticeNodeWithPrevConstraints<TestNode> {
 public:
  using TextLatticeNodeWithPrevConstraints<
      TestNode>::TextLatticeNodeWithPrevConstraints;

  void Clear() { TextLatticeNodeWithPrevConstraints<TestNode>::Clear(); }
};

std::ostream& operator<<(std::ostream& os, const TestNode* test_node) {
  return os << test_node->DebugString();
}

class Lattice : public TextLattice<Lattice, TestNode> {};
class LatticeWithPrevConstraints
    : public TextLatticeWithPrevConstraints<LatticeWithPrevConstraints,
                                            TestNodeWithPrevConstraints> {};

class CustomEdgeConstraintLattice
    : public TextLatticeWithCustomEdgeConstraint<CustomEdgeConstraintLattice,
                                                 TestNode> {
  using Base = TextLatticeWithCustomEdgeConstraint<CustomEdgeConstraintLattice,
                                                   TestNode>;

 public:
  using Base::allocator_type;
  using Base::Insert;
  using Base::value_type;

  bool has_edge(const TestNode* lnode, const TestNode* rnode) const {
    if (lnode == bos_node() || rnode == eos_node()) return true;
    return lnode->id == rnode->id;
  }
};

TEST(TextLatticeTest, Basic) {
  Lattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("ニツ池"));
  const TestNode* node_0_2a = lattice.Insert(0, 2);  // ニツ
  const TestNode* node_0_2b = lattice.Insert(0, 2);  // ニツ
  const TestNode* node_0_1 = lattice.Insert(0, 1);   // ニ
  const TestNode* node_1_2 = lattice.Insert(1, 2);   // ツ
  const TestNode* node_2_3a = lattice.Insert(2, 3);  // 池
  const TestNode* node_2_3b = lattice.Insert(2, 3);  // 池
  EXPECT_THAT(
      lattice.begin_nodes(),
      ElementsAre(ElementsAre(node_0_2a, node_0_2b, node_0_1),
                  ElementsAre(node_1_2), ElementsAre(node_2_3a, node_2_3b),
                  ElementsAre(lattice.eos_node())));
  EXPECT_THAT(
      lattice.end_nodes(),
      ElementsAre(ElementsAre(lattice.bos_node()), ElementsAre(node_0_1),
                  ElementsAre(node_0_2a, node_0_2b, node_1_2),
                  ElementsAre(node_2_3a, node_2_3b)));
}

TEST(TextLatticeTest, RemoveEdges) {
  LatticeWithPrevConstraints lattice;
  ABSL_ASSERT_OK(lattice.SetText("ニツ池"));
  auto* node_0_2a = lattice.Insert(0, 2);  // ニツ
  node_0_2a->id = "A";
  auto* node_0_2b = lattice.Insert(0, 2);  // ニツ
  node_0_2b->id = "B";
  lattice.Insert(0, 1);                    // ニ
  lattice.Insert(1, 2);                    // ツ
  auto* node_2_3a = lattice.Insert(2, 3);  // 池
  node_2_3a->id = "A";
  auto* node_2_3b = lattice.Insert(2, 3);  // 池
  node_2_3b->id = "B";

  absl::flat_hash_set<TestNodeWithPrevConstraints*> lnodes({node_0_2a});
  std::vector<TestNodeWithPrevConstraints*> rnodes({node_2_3a});
  lattice.RemoveEdges(lnodes, absl::MakeSpan(rnodes));

  EXPECT_EQ(lattice.DebugString(),
            "A: 0, 2, ニツ\n"
            "B: 0, 2, ニツ\n"
            "0, 1, ニ\n"
            "1, 2, ツ\n"
            "A: 2, 3, 池 <- B: 0, 2, ニツ | 1, 2, ツ\n"
            "B: 2, 3, 池\n");
}

TEST(TextLatticeTest, CustomEdgeConstraintLattice) {
  CustomEdgeConstraintLattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("ニツ池"));
  auto* node_0_2a = lattice.Insert(0, 2);  // ニツ
  node_0_2a->id = "A";
  auto* node_0_2b = lattice.Insert(0, 2);  // ニツ
  node_0_2b->id = "B";
  auto* node_2_3a = lattice.Insert(2, 3);  // 池
  node_2_3a->id = "A";
  auto* node_2_3b = lattice.Insert(2, 3);  // 池
  node_2_3b->id = "B";

  EXPECT_TRUE(lattice.has_edge(lattice.bos_node(), node_0_2a));
  EXPECT_TRUE(lattice.has_edge(lattice.bos_node(), node_0_2b));
  EXPECT_TRUE(lattice.has_edge(node_0_2a, node_2_3a));
  EXPECT_FALSE(lattice.has_edge(node_0_2a, node_2_3b));
  EXPECT_FALSE(lattice.has_edge(node_0_2b, node_2_3a));
  EXPECT_TRUE(lattice.has_edge(node_0_2b, node_2_3b));
  EXPECT_TRUE(lattice.has_edge(node_2_3a, lattice.eos_node()));
  EXPECT_TRUE(lattice.has_edge(node_2_3b, lattice.eos_node()));

  EXPECT_THAT(lattice.prev_nodes(node_2_3a), ElementsAre(node_0_2a));
  EXPECT_THAT(lattice.prev_nodes(node_2_3b), ElementsAre(node_0_2b));
}

}  // namespace
}  // namespace subako_nlp
