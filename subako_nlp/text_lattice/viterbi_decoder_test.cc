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

#include "subako_nlp/text_lattice/viterbi_decoder.h"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <optional>
#include <ostream>
#include <string>
#include <vector>

#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/text_lattice/text_lattice.h"
#include "subako_nlp/text_lattice/text_lattice_node.h"
#include "subako_nlp/text_lattice/viterbi_decoder_node_data.h"

namespace subako_nlp {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;

struct TestNode : public TextLatticeViterbiDecoderNodeData<> {
  absl::string_view pron;
  float score = 0;

  // Decoding control attributes.
  bool annotation_mismatch = false;
  bool annotation_inserted = false;

  bool is_annotation_mismatch() const { return annotation_mismatch; }
  bool is_annotation_inserted() const { return annotation_inserted; }

  void Clear() {
    TextLatticeViterbiDecoderNodeData<>::Clear();
    pron = {};
    score = 0;
    annotation_mismatch = annotation_inserted = false;
  }

  std::string DebugString() const {
    return absl::StrCat("TestNode(", begin(), ", ", end(), ", ", surface(),
                        ", ", pron, ")");
  }
};

std::ostream& operator<<(std::ostream& os, const TestNode& node) {
  return os << node.DebugString();
}

std::ostream& operator<<(std::ostream& os, const TestNode* node) {
  return os << *node;
}

class TestNodeWithPrevConstraints
    : public TextLatticeNodeWithPrevConstraints<TestNode> {
 public:
  using TextLatticeNodeWithPrevConstraints<
      TestNode>::TextLatticeNodeWithPrevConstraints;

  void Clear() { TextLatticeNodeWithPrevConstraints<TestNode>::Clear(); }
};

float RightNodeScore(const TestNode& lnode, const TestNode& rnode) {
  return rnode.score;
}

class TestLattice : public TextLattice<TestLattice, TestNode> {
 public:
  using TextLattice<TestLattice, TestNode>::Insert;

  TestNode* Insert(size_t begin, size_t end, absl::string_view pron,
                   float score) {
    TestNode* result = Insert(begin, end);
    result->pron = pron;
    result->score = score;
    return result;
  }

  void set_annotation_mismatch_allowed(bool value) {
    annotation_mismatch_allowed_ = value;
  }

  void set_annotation_inserted_allowed(bool value) {
    annotation_inserted_allowed_ = value;
  }

  bool IsNodeAllowed(const TestNode* node) const {
    return !(
        (!annotation_mismatch_allowed_ && node->is_annotation_mismatch()) ||
        (!annotation_inserted_allowed_ && node->is_annotation_inserted()));
  }

  bool annotation_mismatch_allowed_ = false;
  bool annotation_inserted_allowed_ = true;
};

class TestLatticeWithPrevConstraints
    : public TextLatticeWithPrevConstraints<TestLatticeWithPrevConstraints,
                                            TestNodeWithPrevConstraints> {};

// Returns nodes exactly at the span of [begin, end).
template <typename LatticeT>
std::vector<typename LatticeT::value_type*> GetNodes(const LatticeT& lattice,
                                                     int begin, int end) {
  std::vector<typename LatticeT::value_type*> results;
  for (auto* node : lattice.begin_nodes(begin))
    if (node->end() == end) results.push_back(node);
  return results;
}

TEST(VirterbiDecoderTest, DecodeTest) {
  TestLattice lattice;
  ABSL_EXPECT_OK(lattice.SetText("家入レオ"));

  TextLatticeViterbiDecoder<TestLattice> decoder(RightNodeScore);
  EXPECT_TRUE(decoder.Decode(lattice).empty());
  EXPECT_THAT(lattice.each_begin_node(), IsEmpty());

  lattice.Insert(0, 1)->score = 0.1;
  lattice.Insert(1, 2)->score = 0.1;
  lattice.Insert(2, 3)->score = 0.1;
  lattice.Insert(3, 4)->score = 0.1;
  lattice.Insert(0, 2)->score = 1.0;
  lattice.Insert(2, 4)->score = 1.0;
  lattice.Insert(0, 3)->score = -1.0;
  lattice.Insert(1, 3)->score = -1.0;

  {
    const auto v = decoder.Decode(lattice);
    ASSERT_EQ(2, v.size());
    EXPECT_EQ("家入", v[0]->surface());
    EXPECT_EQ("レオ", v[1]->surface());
  }

  // The node has partial annotation and request a partial decoding.
  lattice.set_annotation_mismatch_allowed(false);

  {
    GetNodes(lattice, 0, 2)[0]->annotation_mismatch = true;
    const auto v = decoder.Decode(lattice);
    ASSERT_EQ(3, v.size());
    EXPECT_EQ("家", v[0]->surface());
    EXPECT_EQ("入", v[1]->surface());
    EXPECT_EQ("レオ", v[2]->surface());
  }

  {
    GetNodes(lattice, 2, 4)[0]->annotation_mismatch = true;
    const auto v = decoder.Decode(lattice);
    ASSERT_EQ(4, v.size());
    EXPECT_EQ("家", v[0]->surface());
    EXPECT_EQ("入", v[1]->surface());
    EXPECT_EQ("レ", v[2]->surface());
    EXPECT_EQ("オ", v[3]->surface());
  }

  {
    GetNodes(lattice, 0, 1)[0]->annotation_mismatch = true;
    const auto v = decoder.Decode(lattice);
    ASSERT_EQ(2, v.size());
    EXPECT_EQ("家入レ", v[0]->surface());
    EXPECT_EQ("オ", v[1]->surface());
  }

  {
    GetNodes(lattice, 0, 3)[0]->annotation_mismatch = true;
    const auto v = decoder.Decode(lattice);
    EXPECT_EQ(0, v.size());
  }

  // request a full decoding.
  {
    lattice.set_annotation_mismatch_allowed(true);
    const auto v = decoder.Decode(lattice);
    ASSERT_EQ(2, v.size());
    EXPECT_EQ("家入", v[0]->surface());
    EXPECT_EQ("レオ", v[1]->surface());
  }

  // Override scoring function.
  {
    TextLatticeViterbiDecoder<TestLattice> decoder_shorter_is_better(
        [](const TestNode& lnode, const TestNode& rnode) {
          // shorter word is better.
          if (lnode.surface().size() == 3 && rnode.surface().size() == 3)
            return 10;
          return 0;
        });

    const auto v = decoder_shorter_is_better.Decode(lattice);
    ASSERT_EQ(4, v.size());
    EXPECT_EQ("家", v[0]->surface());
    EXPECT_EQ("入", v[1]->surface());
    EXPECT_EQ("レ", v[2]->surface());
    EXPECT_EQ("オ", v[3]->surface());
  }

  {
    TextLatticeViterbiDecoder<TestLattice> decoder_longer_is_better(
        [](const TestNode& lnode, const TestNode& rnode) {
          // longer word is better.
          if (lnode.surface().size() > 3 && rnode.surface().size() > 3)
            return 10;
          return 0;
        });

    const auto v = decoder_longer_is_better.Decode(lattice);
    ASSERT_EQ(2, v.size());
    EXPECT_EQ("家入", v[0]->surface());
    EXPECT_EQ("レオ", v[1]->surface());
  }

  EXPECT_EQ(8, lattice.each_begin_node().size());
}

TEST(VirterbiDecoderTest, NBestTest) {
  TestLattice lattice;
  ABSL_EXPECT_OK(lattice.SetText("ABC"));

  TextLatticeViterbiDecoder<TestLattice> decoder(RightNodeScore);
  EXPECT_TRUE(decoder.Decode(lattice).empty());
  EXPECT_THAT(lattice.each_begin_node(), IsEmpty());

  lattice.Insert(0, 1)->score = 0.1;
  lattice.Insert(1, 2)->score = 0.2;
  lattice.Insert(2, 3)->score = 0.3;
  lattice.Insert(0, 2)->score = 0.1;
  lattice.Insert(1, 3)->score = 0.2;
  lattice.Insert(0, 3)->score = 0.0;

  {
    const auto v = decoder.NBest(lattice, 4);
    ASSERT_EQ(4, v.size());

    EXPECT_EQ("A", v[0][0]->surface());
    EXPECT_EQ("B", v[0][1]->surface());
    EXPECT_EQ("C", v[0][2]->surface());

    EXPECT_EQ("AB", v[1][0]->surface());
    EXPECT_EQ("C", v[1][1]->surface());

    EXPECT_EQ("A", v[2][0]->surface());
    EXPECT_EQ("BC", v[2][1]->surface());

    EXPECT_EQ("ABC", v[3][0]->surface());
  }
}

TEST(VirterbiDecoderTest, DecodeWithPathConstraintTest) {
  TestLattice lattice;
  ABSL_EXPECT_OK(lattice.SetText("ABC"));

  lattice.Insert(0, 1)->score = 0.1;
  lattice.Insert(1, 2)->score = 0.2;
  lattice.Insert(2, 3)->score = 0.3;
  lattice.Insert(0, 2)->score = 0.1;
  lattice.Insert(1, 3)->score = 0.2;
  lattice.Insert(0, 3)->score = 0.0;

  auto constraint = [](absl::Span<const TestNode* const> path) {
    for (const auto* node : path) {
      if (node->surface() == "AB") return true;
    }
    return false;
  };

  auto path = TextLatticeViterbiDecoder<TestLattice>::DecodeWithPathConstraint(
      lattice, RightNodeScore, constraint, 10);

  ASSERT_FALSE(path.empty());
  ASSERT_EQ(2, path.size());
  EXPECT_EQ("AB", path[0]->surface());
  EXPECT_EQ("C", path[1]->surface());
}
TEST(VirterbiDecoderTest, NBestEdgeConstraintsTest) {
  TestLatticeWithPrevConstraints lattice;
  ABSL_EXPECT_OK(lattice.SetText("ABC"));
  lattice.Insert(0, 1)->score = 1;                              // A
  lattice.Insert(1, 2)->score = 1;                              // B
  TestNodeWithPrevConstraints* ab_node = lattice.Insert(0, 2);  // AB
  ab_node->score = 1;
  TestNodeWithPrevConstraints* c_node = lattice.Insert(2, 3);  // C
  c_node->score = 1;
  lattice.add_constraint(ab_node, c_node);

  // There is no A -> B -> C path because there is no edge from C to B.
  TextLatticeViterbiDecoder<TestLatticeWithPrevConstraints> decoder{
      RightNodeScore};
  const std::vector<std::vector<TestNodeWithPrevConstraints*>> paths =
      decoder.NBest(lattice, 10);

  EXPECT_THAT(paths, ElementsAre(ElementsAre(ab_node, c_node)));
}

TEST(ViterbiDecoderTest, NBest2RegressionTest) {
  TestLattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("岐阜県幼児遊び場"));
  TestNode* gifu = lattice.Insert(0, 2, "ぎふ", -4.14205);         // 岐阜
  TestNode* ken = lattice.Insert(2, 3, "けん", -1.30315);          // 県
  TestNode* agata = lattice.Insert(2, 3, "あがた", -2.80418);      // 県
  TestNode* youji = lattice.Insert(3, 5, "ようじ", -5.35886);      //  幼児
  TestNode* asobiba = lattice.Insert(5, 8, "あそびば", -7.40105);  // 遊び場

  lattice.Insert(0, 1, "き", -4.65334);      // 岐
  lattice.Insert(0, 1, "ふなど", -5.59771);  // 岐
  lattice.Insert(1, 2, "おか", -5.35142);    // 阜

  lattice.Insert(3, 4, "よう", -5.19911);    // 幼
  lattice.Insert(3, 4, "おさな", -5.01844);  // 幼
  lattice.Insert(4, 5, "こ", -4.76795);      // 児
  lattice.Insert(4, 5, "ご", -5.12166);      // 児
  lattice.Insert(4, 5, "じ", -4.51186);      // 児

  lattice.Insert(5, 7, "あそび", -5.59536);  // 遊び
  lattice.Insert(5, 7, "すさび", -8.19654);  // 遊び
  lattice.Insert(5, 6, "ゆう", -4.51805);    // 遊
  lattice.Insert(6, 7, "び", -6.47713);      // び

  lattice.Insert(7, 8, "ば", -4.87376);      // 場
  lattice.Insert(7, 8, "じょう", -6.38137);  // 場

  TextLatticeViterbiDecoder<TestLattice> decoder{RightNodeScore};
  EXPECT_THAT(decoder.NBest(lattice, 2),
              ElementsAre(ElementsAre(gifu, ken, youji, asobiba),
                          ElementsAre(gifu, agata, youji, asobiba)));
}

TEST(LatticeTest, DecodeFromIncompleteLatticeTest) {
  TextLatticeViterbiDecoder<TestLattice> decoder(RightNodeScore);
  {
    TestLattice lattice;
    ABSL_EXPECT_OK(lattice.SetText("ABC"));
    EXPECT_TRUE(decoder.Decode(lattice).empty());

    lattice.Insert(0, 1);
    EXPECT_TRUE(decoder.Decode(lattice).empty());

    lattice.Insert(1, 2);
    lattice.Insert(2, 3);
    EXPECT_FALSE(decoder.Decode(lattice).empty());
  }

  {
    TestLattice lattice;
    ABSL_EXPECT_OK(lattice.SetText("ABC"));
    EXPECT_TRUE(decoder.Decode(lattice).empty());

    // [1,2) is incomplete, but there is at least one path
    // from bos to eos.
    lattice.Insert(0, 2);
    lattice.Insert(1, 2);
    lattice.Insert(2, 3);
    EXPECT_FALSE(decoder.Decode(lattice).empty());
  }
}

TEST(LatticeTest, DecodeDisconnectedFromBosTest) {
  TestLattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("The"));

  auto* the_node = lattice.Insert(0, 3);  // The
  lattice.Insert(1, 3);                   // he

  TextLatticeViterbiDecoder<TestLattice> decoder(RightNodeScore);
  EXPECT_THAT(decoder.Decode(lattice), ElementsAre(the_node));
}

TEST(LatticeTest, DecodeDisconnectedFromBosOutOfOrderTest) {
  TestLattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("The"));

  lattice.Insert(1, 3);                   // he
  auto* the_node = lattice.Insert(0, 3);  // The

  TextLatticeViterbiDecoder<TestLattice> decoder(RightNodeScore);
  EXPECT_THAT(decoder.Decode(lattice), ElementsAre(the_node));
}

TEST(LatticeTest, PrevConstraintsTest) {
  TestLatticeWithPrevConstraints lattice;
  ABSL_ASSERT_OK(lattice.SetText("ABCD"));
  auto* best_lnode = lattice.Insert(0, 1);
  best_lnode->score = 10;

  auto* allowed_lnode = lattice.Insert(0, 1);
  allowed_lnode->score = 1;

  auto* rnode = lattice.Insert(1, 4);

  TextLatticeViterbiDecoder<TestLatticeWithPrevConstraints> decoder(
      RightNodeScore);

  // Without constraints, best_lnode has a better score
  ASSERT_THAT(decoder.Decode(lattice), ElementsAre(best_lnode, rnode));

  // When best_lnode is disallowed, we choose allowed_lnode instead.
  lattice.add_constraint(allowed_lnode, rnode);
  ASSERT_THAT(decoder.Decode(lattice), ElementsAre(allowed_lnode, rnode));
}

TEST(LatticeTest, PrevConstraintsEosTest) {
  TestLatticeWithPrevConstraints lattice;
  ABSL_ASSERT_OK(lattice.SetText("A"));
  auto* best_lnode = lattice.Insert(0, 1);
  best_lnode->score = 10;

  auto* allowed_lnode = lattice.Insert(0, 1);
  allowed_lnode->score = 1;

  // Without constraints, best_lnode has a better score
  TextLatticeViterbiDecoder<TestLatticeWithPrevConstraints> decoder(
      RightNodeScore);
  ASSERT_THAT(decoder.Decode(lattice), ElementsAre(best_lnode));

  // When best_lnode is disallowed, we choose allowed_lnode instead.
  lattice.add_constraint(allowed_lnode, lattice.eos_node());
  ASSERT_THAT(decoder.Decode(lattice), ElementsAre(allowed_lnode));
}

TEST(LatticeTest, AnnotationInsertedAllowedTest) {
  TestLattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("A"));
  TextLatticeViterbiDecoder<TestLattice> decoder(RightNodeScore);
  {
    auto* node = lattice.Insert(0, 1);
    node->annotation_inserted = true;
    EXPECT_THAT(decoder.Decode(lattice), Not(IsEmpty()));
    lattice.set_annotation_inserted_allowed(false);
    EXPECT_THAT(decoder.Decode(lattice), IsEmpty());
  }

  // Setting a new sentence should not reset decoding settings.
  ABSL_ASSERT_OK(lattice.SetText("B"));
  {
    auto* node = lattice.Insert(0, 1);
    node->annotation_inserted = true;
    EXPECT_THAT(decoder.Decode(lattice), IsEmpty());
  }
}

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
    return lnode->pron == rnode->pron;
  }

  TestNode* Insert(size_t begin, size_t end, absl::string_view pron,
                   float score) {
    TestNode* result = Insert(begin, end);
    result->pron = pron;
    result->score = score;
    return result;
  }
};

TEST(CustomEdgeConstraintLatticeTest, DecodeTest) {
  CustomEdgeConstraintLattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("ABC"));

  // Group X (pron = "X"):
  auto* node_0_1_x = lattice.Insert(0, 1, "X", 10.0);
  auto* node_1_2_x = lattice.Insert(1, 2, "X", 10.0);
  auto* node_2_3_x = lattice.Insert(2, 3, "X", 1.0);

  // Group Y (pron = "Y"):
  auto* node_0_1_y = lattice.Insert(0, 1, "Y", 5.0);
  auto* node_1_2_y = lattice.Insert(1, 2, "Y", 5.0);
  auto* node_2_3_y = lattice.Insert(2, 3, "Y", 20.0);

  TextLatticeViterbiDecoder<CustomEdgeConstraintLattice> decoder(
      RightNodeScore);

  // Under custom edge constraint, the best valid path must be Y -> Y -> Y.
  // The higher scoring mismatched paths (e.g. X -> X -> Y with score 40.0)
  // are not allowed.
  EXPECT_THAT(decoder.Decode(lattice),
              ElementsAre(node_0_1_y, node_1_2_y, node_2_3_y));

  // We can also verify NBest returns paths in the correct order:
  // 1st: Y -> Y -> Y (score = 30)
  // 2nd: X -> X -> X (score = 21)
  auto paths = decoder.NBest(lattice, 2);
  ASSERT_EQ(paths.size(), 2);
  EXPECT_THAT(paths[0], ElementsAre(node_0_1_y, node_1_2_y, node_2_3_y));
  EXPECT_THAT(paths[1], ElementsAre(node_0_1_x, node_1_2_x, node_2_3_x));
}

struct TestConstraintState {
  int value = 0;
  TestConstraintState() = default;
  TestConstraintState(int v) : value(v) {}
  bool is_closed_set_eligible() const { return true; }
  friend bool operator==(const TestConstraintState& a,
                         const TestConstraintState& b) = default;
  friend bool operator==(const TestConstraintState& a, int b) {
    return a.value == b;
  }
  friend bool operator>=(const TestConstraintState& a, int b) {
    return a.value >= b;
  }
  template <typename H>
  friend H AbslHashValue(H h, const TestConstraintState& s) {
    return H::combine(std::move(h), s.value);
  }
};

TEST(TextLatticeViterbiDecoderTest, DecodeWithConstrainedSearchTest) {
  TestLattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("ABC"));

  // Path 1 (high score, but violates constraint): Insert A (score 10),
  // Insert A (score 10) -> total 20
  lattice.Insert(0, 1, "A", 10.0);
  lattice.Insert(1, 3, "A", 10.0);

  // Path 2 (lower score, but satisfies constraint): node_0_2_c (score 5),
  // node_2_3_d (score 5) -> total 10
  auto* node_0_2_c = lattice.Insert(0, 2, "C", 5.0);
  auto* node_2_3_d = lattice.Insert(2, 3, "C", 5.0);

  // Constraint search: require the path to have exactly two nodes,
  // where the first node ends at 2 (spanning [0, 2]).
  // StateT is an integer representing how many nodes remain to be matched from
  // the right: 2, then 1, then 0.
  TestConstraintState initial_state = 2;

  auto transition =
      [](const TestNode* lnode,
         const auto& path_to_end) -> std::optional<TestConstraintState> {
    TestConstraintState state = (*path_to_end.begin()).state;
    if (state == 2) {
      if (lnode->begin() == 2 && lnode->end() == 3) return 1;
      return std::nullopt;
    }
    if (state == 1) {
      if (lnode->begin() == 0 && lnode->end() == 2) return 0;
      return std::nullopt;
    }
    if (state == 0) {
      if (lnode->end() == 0) return 0;
      return std::nullopt;
    }
    return std::nullopt;
  };

  auto is_satisfied = [](TestConstraintState state) { return state == 0; };

  auto path =
      TextLatticeViterbiDecoder<TestLattice>::DecodeWithConstrainedSearch(
          lattice, RightNodeScore, initial_state, transition, is_satisfied);

  EXPECT_THAT(path, ElementsAre(node_0_2_c, node_2_3_d));
}

TEST(TextLatticeViterbiDecoderTest,
     DecodeWithConstrainedSearchPassesPathToEnd) {
  static_assert(std::forward_iterator<TextLatticeViterbiPathToEnd<
                    TestNode, TestConstraintState>::Iterator>);

  TestLattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("ABC"));

  lattice.Insert(0, 1, "A", 10.0);
  lattice.Insert(1, 3, "B", 10.0);
  auto* node_0_2_c = lattice.Insert(0, 2, "C", 5.0);
  auto* node_2_3_d = lattice.Insert(2, 3, "D", 5.0);

  // Transition function uses `path_to_end` to inspect the predecessor node.
  // Constrain the search to choose path 2 by checking that when transitioning
  // to a node ending at 2, its predecessor in `path_to_end` is node_2_3_d.
  auto transition =
      [&](const TestNode* lnode,
          const auto& path_to_end) -> std::optional<TestConstraintState> {
    TestConstraintState state = (*path_to_end.begin()).state;
    if (state == 2) {
      if (lnode == node_2_3_d) return 1;
      return std::nullopt;
    }
    if (state == 1) {
      if (lnode == node_0_2_c && !path_to_end.empty() &&
          (*path_to_end.begin()).node == node_2_3_d) {
        // Also verify range-for iteration yields the expected nodes and states.
        std::vector<const TestNode*> visited_nodes;
        for (const auto& s : path_to_end) {
          visited_nodes.push_back(s.node);
        }
        EXPECT_FALSE(visited_nodes.empty());
        EXPECT_EQ(visited_nodes.front(), node_2_3_d);

        for (const auto& s : path_to_end) {
          EXPECT_NE(s.node, nullptr);
          EXPECT_GE(s.state, 0);
        }
        return 0;
      }
      return std::nullopt;
    }
    if (state == 0) {
      if (lnode->end() == 0) return 0;
      return std::nullopt;
    }
    return std::nullopt;
  };

  auto is_satisfied = [](TestConstraintState state) { return state == 0; };

  auto path =
      TextLatticeViterbiDecoder<TestLattice>::DecodeWithConstrainedSearch(
          lattice, RightNodeScore, TestConstraintState(2), transition,
          is_satisfied);

  EXPECT_THAT(path, ElementsAre(node_0_2_c, node_2_3_d));
}

TEST(TextLatticeViterbiDecoderTest,
     DecodeWithConstrainedSearchUnsatisfiableIsBounded) {
  constexpr std::size_t kMaxHypotheses =
      TextLatticeViterbiDecoder<TestLattice>::kMaxConstrainedSearchHypotheses;

  // Nodes of length 1 and 2 at every position give Fibonacci(60) paths.
  constexpr int kTextLength = 60;
  TestLattice lattice;
  ABSL_ASSERT_OK(lattice.SetText(std::string(kTextLength, 'a')));
  for (int i = 0; i < kTextLength; ++i) {
    lattice.Insert(i, i + 1, "a", 1.0);
    if (i + 2 <= kTextLength) lattice.Insert(i, i + 2, "aa", 1.0);
  }

  // The constraint is never satisfied. Past 2 * kMaxHypotheses, every
  // expansion is pruned so that an unbounded search still terminates.
  std::size_t num_transitions = 0;
  auto transition =
      [&num_transitions](
          const TestNode* lnode,
          const auto& path_to_end) -> std::optional<TestConstraintState> {
    if (++num_transitions > 2 * kMaxHypotheses) return std::nullopt;
    return (*path_to_end.begin()).state;
  };
  auto is_satisfied = [](TestConstraintState state) { return false; };

  EXPECT_THAT(
      TextLatticeViterbiDecoder<TestLattice>::DecodeWithConstrainedSearch(
          lattice, RightNodeScore, TestConstraintState(0), transition,
          is_satisfied),
      IsEmpty());
  EXPECT_LE(num_transitions, kMaxHypotheses);
}

// Tracks how many instances are alive, to observe how many hypotheses the
// constrained search holds at once.
struct LiveCountedState {
  LiveCountedState() { Track(1); }
  LiveCountedState(const LiveCountedState&) { Track(1); }
  LiveCountedState& operator=(const LiveCountedState&) = default;
  ~LiveCountedState() { Track(-1); }

  bool is_closed_set_eligible() const { return true; }

  static void Track(int delta) {
    live += delta;
    max_live = std::max(max_live, live);
  }

  friend bool operator==(const LiveCountedState&, const LiveCountedState&) {
    return true;
  }

  template <typename H>
  friend H AbslHashValue(H h, const LiveCountedState&) {
    return H::combine(std::move(h), 0);
  }

  static inline int live = 0;
  static inline int max_live = 0;
};

TEST(TextLatticeViterbiDecoderTest,
     DecodeWithConstrainedSearchFreesPrunedHypotheses) {
  constexpr int kMaxHypotheses =
      TextLatticeViterbiDecoder<TestLattice>::kMaxConstrainedSearchHypotheses;

  constexpr int kTextLength = 60;
  TestLattice lattice;
  ABSL_ASSERT_OK(lattice.SetText(std::string(kTextLength, 'a')));
  for (int i = 0; i < kTextLength; ++i) {
    lattice.Insert(i, i + 1, "a", 1.0);
    if (i + 2 <= kTextLength) lattice.Insert(i, i + 2, "aa", 1.0);
  }

  auto transition =
      [](const TestNode* lnode,
         const auto& path_to_end) -> std::optional<LiveCountedState> {
    return (*path_to_end.begin()).state;
  };
  auto is_satisfied = [](const LiveCountedState& state) { return false; };

  LiveCountedState::max_live = 0;
  EXPECT_THAT(
      TextLatticeViterbiDecoder<TestLattice>::DecodeWithConstrainedSearch(
          lattice, RightNodeScore, LiveCountedState(), transition,
          is_satisfied),
      IsEmpty());
  // Hypotheses dropped from the agenda must be freed rather than kept until
  // the search ends, which would keep all `kMaxHypotheses` alive.
  EXPECT_LT(LiveCountedState::max_live, kMaxHypotheses / 2);
  EXPECT_EQ(LiveCountedState::live, 0);
}

TEST(TextLatticeViterbiDecoderTest,
     DecodeWithConstrainedSearchImmediatelyReclaimsDeadEnds) {
  // Construct a lattice where a valid path exists, but many dead-end branches
  // with higher scores are explored first and pruned by transition().
  constexpr int kTextLength = 30;
  TestLattice lattice;
  ABSL_ASSERT_OK(lattice.SetText(std::string(kTextLength, 'a')));
  for (int i = 0; i < kTextLength; ++i) {
    lattice.Insert(i, i + 1, "a", 1.0);
    // Add parallel candidate edges with higher scores so A* explores them
    // first.
    if (i + 2 <= kTextLength) {
      lattice.Insert(i, i + 2, "aa", 2.0);
    }
  }

  // Reject all "aa" nodes (span length 2) in transition.
  int dead_ends = 0;
  auto transition =
      [&dead_ends](const TestNode* lnode,
                   const auto& path_to_end) -> std::optional<LiveCountedState> {
    if (lnode->end() - lnode->begin() == 2) {
      ++dead_ends;
      return std::nullopt;
    }
    return (*path_to_end.begin()).state;
  };
  auto is_satisfied = [](const LiveCountedState& state) { return true; };

  LiveCountedState::live = 0;
  LiveCountedState::max_live = 0;
  auto path =
      TextLatticeViterbiDecoder<TestLattice>::DecodeWithConstrainedSearch(
          lattice, RightNodeScore, LiveCountedState(), transition,
          is_satisfied);

  EXPECT_EQ(path.size(), kTextLength);
  EXPECT_GT(dead_ends, 20);
  // Because dead-end branches are reaped immediately via intrusive ref counts,
  // hypotheses are recycled from the pool freelist and stay within the initial
  // chunk allocation rather than growing with the total number of dead ends.
  EXPECT_LE(LiveCountedState::max_live, 1100);
  EXPECT_EQ(LiveCountedState::live, 0);
}

TEST(TextLatticeViterbiDecoderTest, NBestLargeLatticeReclaimsHypotheses) {
  constexpr int kTextLength = 20;
  const std::string text(kTextLength, 'a');
  TestLattice lattice;
  ABSL_ASSERT_OK(lattice.SetText(text));
  for (int i = 0; i < kTextLength; ++i) {
    lattice.Insert(i, i + 1, "a", 1.0);
    if (i + 2 <= kTextLength) {
      lattice.Insert(i, i + 2, "aa", 1.5);
    }
  }

  TextLatticeViterbiDecoder<TestLattice> decoder(RightNodeScore);
  const std::vector<std::vector<TestNode*>> paths = decoder.NBest(lattice, 50);
  EXPECT_EQ(paths.size(), 50);
}

TEST(TextLatticeViterbiDecoderTest, DecodeWithPathConstraintMultipleTries) {
  constexpr int kTextLength = 4;
  const std::string text(kTextLength, 'a');
  TestLattice lattice;
  ABSL_ASSERT_OK(lattice.SetText(text));
  for (int i = 0; i < kTextLength; ++i) {
    lattice.Insert(i, i + 1, "a", 1.0);
    if (i + 2 <= kTextLength) {
      lattice.Insert(i, i + 2, "aa", 3.0);
    }
  }

  // Require path to only have nodes of length 1 ("a"), forcing it to reject
  // the higher-scoring "aa" paths across multiple tries before finding
  // the all-"a" path.
  int tries_count = 0;
  auto constraint = [&tries_count](absl::Span<const TestNode* const> path) {
    ++tries_count;
    for (const TestNode* node : path) {
      if (node->surface() != "a") return false;
    }
    return true;
  };

  std::vector<TestNode*> path =
      TextLatticeViterbiDecoder<TestLattice>::DecodeWithPathConstraint(
          lattice, RightNodeScore, constraint, 10);
  ASSERT_EQ(path.size(), kTextLength);
  EXPECT_GT(tries_count, 1);
  for (const TestNode* node : path) {
    EXPECT_EQ(node->surface(), "a");
  }
}

TEST(TextLatticeViterbiDecoderTest,
     DecodeWithConstrainedSearchPrunesDuplicateStates) {
  // Construct a diamond lattice where two different branches reach an
  // intermediate node with the same constraint state:
  //   EOS -> [3, 4] -> [2, 3] (branch A, high score) -> [1, 2] -> [0, 1]
  //                 -> [2, 3] (branch B, low score)  -> [1, 2] -> [0, 1]
  TestLattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("ABCD"));

  auto* node_0_1 = lattice.Insert(0, 1, "A", 1.0);
  auto* node_1_2 = lattice.Insert(1, 2, "B", 1.0);
  auto* node_2_3_high = lattice.Insert(2, 3, "C1", 20.0);
  lattice.Insert(2, 3, "C2", 5.0);
  auto* node_3_4 = lattice.Insert(3, 4, "D", 1.0);

  int node_0_1_transitions = 0;
  auto transition =
      [&](const TestNode* lnode,
          const auto& path_to_end) -> std::optional<TestConstraintState> {
    if (lnode == node_0_1) {
      ++node_0_1_transitions;
    }
    return 0;
  };
  auto is_satisfied = [](TestConstraintState state) { return true; };

  auto path =
      TextLatticeViterbiDecoder<TestLattice>::DecodeWithConstrainedSearch(
          lattice, RightNodeScore, TestConstraintState(0), transition,
          is_satisfied);

  EXPECT_THAT(path, ElementsAre(node_0_1, node_1_2, node_2_3_high, node_3_4));
  // node_1_2 was popped and expanded from branch A; when branch B subsequently
  // reaches node_1_2, it is pruned by the closed set so node_0_1 is not
  // transitioned a second time.
  EXPECT_EQ(node_0_1_transitions, 1);
}

TEST(TextLatticeViterbiDecoderTest,
     AStarFastFailsWhenEosUnreachableViaAllowedNodes) {
  // Build an exponential suffix lattice whose prefix is blocked by disallowed
  // nodes: structurally BOS -> EOS is connected, but no allowed path exists.
  constexpr int kTextLength = 60;
  TestLattice lattice;
  ABSL_ASSERT_OK(lattice.SetText(std::string(kTextLength, 'a')));
  lattice.set_annotation_mismatch_allowed(false);
  for (int i = 0; i < kTextLength; ++i) {
    auto* n1 = lattice.Insert(i, i + 1, "a", 1.0);
    if (i == 0) n1->annotation_mismatch = true;
    if (i + 2 <= kTextLength) {
      auto* n2 = lattice.Insert(i, i + 2, "aa", 1.0);
      if (i == 0) n2->annotation_mismatch = true;
    }
  }

  int transition_calls = 0;
  auto transition =
      [&transition_calls](
          const TestNode* lnode,
          const auto& path_to_end) -> std::optional<TestConstraintState> {
    ++transition_calls;
    return (*path_to_end.begin()).state;
  };
  auto is_satisfied = [](TestConstraintState state) { return true; };

  EXPECT_THAT(
      TextLatticeViterbiDecoder<TestLattice>::DecodeWithConstrainedSearch(
          lattice, RightNodeScore, TestConstraintState(0), transition,
          is_satisfied),
      IsEmpty());
  EXPECT_EQ(transition_calls, 0);

  TextLatticeViterbiDecoder<TestLattice> decoder(RightNodeScore);
  EXPECT_THAT(decoder.NBest(lattice, 5), IsEmpty());

  int constraint_calls = 0;
  EXPECT_THAT(TextLatticeViterbiDecoder<TestLattice>::DecodeWithPathConstraint(
                  lattice, RightNodeScore,
                  [&constraint_calls](absl::Span<const TestNode* const>) {
                    ++constraint_calls;
                    return true;
                  },
                  /*max_tries=*/10),
              IsEmpty());
  EXPECT_EQ(constraint_calls, 0);
}

TEST(TextLatticeViterbiDecoderTest, AStarSkipsNodesUnreachableViaAllowedNodes) {
  TestLattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("ABCD"));
  lattice.set_annotation_mismatch_allowed(false);

  // [0, 2) is disallowed, making [2, 3) structurally reachable from BOS but
  // unreachable via allowed nodes.
  auto* disallowed_0_2 = lattice.Insert(0, 2, "AB", 100.0);
  disallowed_0_2->annotation_mismatch = true;
  auto* dead_2_3 = lattice.Insert(2, 3, "C", 100.0);
  auto* allowed_0_3 = lattice.Insert(0, 3, "ABC", 1.0);
  auto* allowed_3_4 = lattice.Insert(3, 4, "D", 1.0);

  bool saw_dead_node = false;
  auto transition =
      [&](const TestNode* lnode,
          const auto& path_to_end) -> std::optional<TestConstraintState> {
    if (lnode == dead_2_3) saw_dead_node = true;
    return (*path_to_end.begin()).state;
  };
  auto is_satisfied = [](TestConstraintState state) { return true; };

  EXPECT_THAT(
      TextLatticeViterbiDecoder<TestLattice>::DecodeWithConstrainedSearch(
          lattice, RightNodeScore, TestConstraintState(0), transition,
          is_satisfied),
      ElementsAre(allowed_0_3, allowed_3_4));
  EXPECT_FALSE(saw_dead_node);

  TextLatticeViterbiDecoder<TestLattice> decoder(RightNodeScore);
  EXPECT_THAT(decoder.NBest(lattice, 5),
              ElementsAre(ElementsAre(allowed_0_3, allowed_3_4)));

  EXPECT_THAT(TextLatticeViterbiDecoder<TestLattice>::DecodeWithPathConstraint(
                  lattice, RightNodeScore,
                  [](absl::Span<const TestNode* const>) { return true; },
                  /*max_tries=*/10),
              ElementsAre(allowed_0_3, allowed_3_4));
}

}  // namespace
}  // namespace subako_nlp
