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

#include "subako_nlp/text_lattice/lattice_viz.h"

#include <string>
#include <vector>

#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/text_lattice/text_lattice.h"
#include "subako_nlp/text_lattice/text_lattice_node.h"

namespace subako_nlp {
namespace {

using ::testing::HasSubstr;
using ::testing::Not;

class TestLattice : public TextLattice<TestLattice, TextLatticeNode> {};

TEST(LatticeVizTest, BasicLattice) {
  TestLattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("abc"));
  auto* n0 = lattice.Insert(0, 1);  // [0, 1) "a"
  lattice.Insert(0, 2);             // [0, 2) "ab"
  auto* n2 = lattice.Insert(1, 2);  // [1, 2) "b"
  auto* n3 = lattice.Insert(2, 3);  // [2, 3) "c"

  std::vector<TextLatticeNode*> best_path = {n0, n2, n3};

  LatticeToVizOptions<TestLattice> options;
  std::string json = LatticeToVizJson(lattice, best_path, options);

  // Compact JSON has no formatting spaces after colons.
  EXPECT_THAT(json, HasSubstr("\"text\":\"abc\""));
  // TestLattice has no constraints, so it is automatically fully connected.
  EXPECT_THAT(json, HasSubstr("\"fullyConnected\":true"));

  // Node verification: surface() should be used as default label.
  EXPECT_THAT(json, HasSubstr("\"begin\":0,\"end\":1,\"label\":\"a\""));
  EXPECT_THAT(json, HasSubstr("\"begin\":1,\"end\":2,\"label\":\"b\""));
  EXPECT_THAT(json, HasSubstr("\"begin\":2,\"end\":3,\"label\":\"c\""));
  EXPECT_THAT(json, HasSubstr("\"cssClasses\":[\"selected\"]"));

  // Default tooltip contains begin and end.
  EXPECT_THAT(json, HasSubstr("\"tooltip\":\"begin: 0 end: 1\""));

  // Check BOS and EOS are not included as nodes.
  EXPECT_THAT(json, Not(HasSubstr("\"label\":\"BOS\"")));
  EXPECT_THAT(json, Not(HasSubstr("\"label\":\"EOS\"")));

  // Selected edges are emitted in fully-connected mode.
  EXPECT_THAT(json, HasSubstr("\"from\":"));
  EXPECT_THAT(json, HasSubstr("\"to\":"));
}

class TestNodeWithConstraints : public TextLatticeNodeWithPrevConstraints<> {
 public:
  void Clear() { TextLatticeNodeWithPrevConstraints<>::Clear(); }
};

class TestConstrainedLattice
    : public TextLatticeWithPrevConstraints<TestConstrainedLattice,
                                            TestNodeWithConstraints> {};

TEST(LatticeVizTest, AutomaticallyDetectsNotFullyConnected) {
  TestConstrainedLattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("abc"));
  auto* n0a = lattice.Insert(0, 1);
  lattice.Insert(0, 1);
  auto* n1 = lattice.Insert(1, 2);
  auto* n2 = lattice.Insert(2, 3);

  // Add constraint on n1 so it only accepts n0a, not n0b.
  lattice.add_constraint(n0a, n1);

  std::vector<TestNodeWithConstraints*> best_path = {n0a, n1, n2};
  std::string json = LatticeToVizJson(lattice, best_path);

  // Since not all nodes have full connectivity from the left, fullyConnected is
  // omitted.
  EXPECT_THAT(json, Not(HasSubstr("\"fullyConnected\"")));
  // In non-fully-connected mode, all valid edges are emitted.
  EXPECT_THAT(json, HasSubstr("\"edges\":["));
}

TEST(LatticeVizTest, CustomOptionsAndEscaping) {
  TestLattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("test \"quote\"\nnewline & 日本語"));
  auto* n0 = lattice.Insert(0, 4);

  LatticeToVizOptions<TestLattice> options;
  options.text = "custom \"text\" 'single'\noverride\x01hex";
  options.show_edge_labels = "always";
  options.node_label = [](const TextLatticeNode& node) {
    return "label \"with quotes\"\nand newline";
  };
  options.node_tooltip = [](const TextLatticeNode& node) {
    return "tip \"1\" <2>";
  };
  options.node_css_classes = [](const TextLatticeNode& node) {
    return std::vector<std::string>{"custom-node-class"};
  };

  std::string json = LatticeToVizJson(lattice, std::vector{n0}, options);

  EXPECT_THAT(
      json,
      HasSubstr(
          "\"text\":\"custom \\\"text\\\" 'single'\\noverride\\u0001hex\""));
  EXPECT_THAT(json, HasSubstr("\"showEdgeLabels\":\"always\""));
  EXPECT_THAT(
      json, HasSubstr("\"label\":\"label \\\"with quotes\\\"\\nand newline\""));
  EXPECT_THAT(json,
              HasSubstr("\"cssClasses\":[\"selected\",\"custom-node-class\"]"));
}

TEST(LatticeVizTest, CustomEdgeOptions) {
  TestLattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("ab"));
  auto* n0 = lattice.Insert(0, 1);
  auto* n1 = lattice.Insert(1, 2);

  LatticeToVizOptions<TestLattice> options;
  options.show_edge_labels = "hover";
  options.edge_label = [](const TextLatticeNode& from,
                          const TextLatticeNode& to) { return "edge_0_1"; };
  options.edge_tooltip = [](const TextLatticeNode& from,
                            const TextLatticeNode& to) {
    return "edge_tooltip_0_1";
  };
  options.edge_css_classes = [](const TextLatticeNode& from,
                                const TextLatticeNode& to) {
    return std::vector<std::string>{"custom-edge-class"};
  };

  std::string json = LatticeToVizJson(lattice, std::vector{n0, n1}, options);

  EXPECT_THAT(json, HasSubstr("\"label\":\"edge_0_1\""));
  EXPECT_THAT(json, HasSubstr("\"tooltip\":\"edge_tooltip_0_1\""));
  EXPECT_THAT(json,
              HasSubstr("\"cssClasses\":[\"selected\",\"custom-edge-class\"]"));
}

// Custom node with DebugAttributes to test default node tooltip.
class NodeWithDebugAttributes : public TextLatticeNode {
 public:
  void DebugAttributes(std::string* out) const {
    absl::StrAppend(out, " ATTR1 ATTR2");
  }
};

class LatticeWithDebugAttributes
    : public TextLattice<LatticeWithDebugAttributes, NodeWithDebugAttributes> {
};

TEST(LatticeVizTest, NodeWithDebugAttributesInTooltip) {
  LatticeWithDebugAttributes lattice;
  ABSL_ASSERT_OK(lattice.SetText("test"));
  lattice.Insert(0, 4);

  std::string json = LatticeToVizJson(lattice);
  EXPECT_THAT(json, HasSubstr("\"tooltip\":\"begin: 0 end: 4 ATTR1 ATTR2\""));
}

TEST(LatticeVizTest, TwoArgOverloadWithoutBestPath) {
  TestLattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("abc"));
  lattice.Insert(0, 1);
  lattice.Insert(1, 2);

  std::string json = LatticeToVizJson(lattice);
  EXPECT_THAT(json, Not(HasSubstr("\"selected\"")));
  EXPECT_THAT(json, HasSubstr("\"text\":\"abc\""));
}

TEST(LatticeVizTest, NodeBoxStylesSerialization) {
  TestLattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("a"));
  lattice.Insert(0, 1);

  LatticeToVizOptions<TestLattice> options;
  options.node_box_styles["semiotic"] = "fill: #e8f5e9; stroke: #34a853;";
  options.node_box_styles["unk"] = "fill: #fffde7;";

  std::string json = LatticeToVizJson(lattice, options);
  EXPECT_THAT(
      json,
      HasSubstr(
          "\"nodeBoxStyles\":{\"semiotic\":\"fill: #e8f5e9; stroke: #34a853;\","
          "\"unk\":\"fill: #fffde7;\"}"));
}

TEST(LatticeVizTest, NodePriorityOrdersNodes) {
  TestLattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("a"));
  auto* n0 = lattice.Insert(0, 1);
  auto* n1 = lattice.Insert(0, 1);
  auto* n2 = lattice.Insert(0, 1);

  LatticeToVizOptions<TestLattice> options;
  options.node_label = [&](const TextLatticeNode& node) {
    if (&node == n0) return "node0";
    if (&node == n1) return "node1";
    if (&node == n2) return "node2";
    return "unknown";
  };
  // Give priority to n2, then n0, then n1
  options.node_priority = [&](const TextLatticeNode& a,
                              const TextLatticeNode& b) {
    auto score = [&](const TextLatticeNode& n) {
      if (&n == n2) return 10.0;
      if (&n == n0) return 5.0;
      return 1.0;
    };
    return score(a) > score(b);
  };

  std::string json = LatticeToVizJson(lattice, options);
  // Verify that nodes are emitted in order: node2, node0, node1
  auto pos2 = json.find("\"label\":\"node2\"");
  auto pos0 = json.find("\"label\":\"node0\"");
  auto pos1 = json.find("\"label\":\"node1\"");

  EXPECT_NE(pos2, std::string::npos);
  EXPECT_NE(pos0, std::string::npos);
  EXPECT_NE(pos1, std::string::npos);

  EXPECT_LT(pos2, pos0);
  EXPECT_LT(pos0, pos1);
}

class TestDisallowedLattice
    : public TextLattice<TestDisallowedLattice, TextLatticeNode> {
 public:
  bool IsNodeAllowed(const TextLatticeNode* node) const {
    return node->begin() == 0;
  }
};

TEST(LatticeVizTest, DisallowedNodesAndEdgesGetDisallowedClass) {
  TestDisallowedLattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("abc"));
  auto* n0 = lattice.Insert(0, 1);
  auto* n1 = lattice.Insert(1, 2);
  lattice.Insert(2, 3);

  std::string json = LatticeToVizJson(lattice, std::vector{n0, n1});
  // n0 is allowed (begin == 0) -> class "selected"
  EXPECT_THAT(json,
              HasSubstr("\"begin\":0,\"end\":1,\"label\":\"a\",\"tooltip\":"
                        "\"begin: 0 end: 1\",\"cssClasses\":[\"selected\"]"));
  // n1 is disallowed (begin == 1) -> class "disallowed", "selected"
  EXPECT_THAT(
      json,
      HasSubstr("\"begin\":1,\"end\":2,\"label\":\"b\",\"tooltip\":\"begin: 1 "
                "end: 2\",\"cssClasses\":[\"disallowed\",\"selected\"]"));
  // Edge between n0 and n1 connects to a disallowed node, so it has
  // "disallowed".
  EXPECT_THAT(json, HasSubstr("\"cssClasses\":[\"disallowed\",\"selected\"]"));
}

TEST(LatticeVizTest, CustomIsNodeAllowedOption) {
  TestLattice lattice;
  ABSL_ASSERT_OK(lattice.SetText("abc"));
  lattice.Insert(0, 1);
  lattice.Insert(1, 2);

  LatticeToVizOptions<TestLattice> options;
  options.is_node_allowed = [](const TestLattice&,
                               const TextLatticeNode& node) {
    return node.begin() != 0;
  };
  std::string json = LatticeToVizJson(lattice, options);
  EXPECT_THAT(json,
              HasSubstr("\"begin\":0,\"end\":1,\"label\":\"a\",\"tooltip\":"
                        "\"begin: 0 end: 1\",\"cssClasses\":[\"disallowed\"]"));
  EXPECT_THAT(json, HasSubstr("\"begin\":1,\"end\":2,\"label\":\"b\""));
}

}  // namespace
}  // namespace subako_nlp
