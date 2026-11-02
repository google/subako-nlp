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

#ifndef SUBAKO_NLP_TEXT_LATTICE_LATTICE_VIZ_H_
#define SUBAKO_NLP_TEXT_LATTICE_LATTICE_VIZ_H_

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "subako_nlp/text_lattice/text_lattice.h"
#include "subako_nlp/text_lattice/text_lattice_node.h"

namespace subako_nlp {

template <typename LatticeT>
  requires std::derived_from<LatticeT,
                             ReadOnlyTextLattice<typename LatticeT::value_type>>
struct LatticeToVizOptions {
  using NodeT = typename LatticeT::value_type;

  // Optional text override. If not set, extracted directly from
  // lattice.utf8_text().
  std::optional<std::string> text;

  // Optional showEdgeLabels: "hover", "always", or "never".
  std::optional<std::string> show_edge_labels;

  // Custom node label extractor.
  std::optional<std::function<std::string(const NodeT&)>> node_label;

  // Custom node tooltip extractor.
  std::optional<std::function<std::string(const NodeT&)>> node_tooltip;

  // Custom edge label extractor.
  std::optional<std::function<std::string(const NodeT&, const NodeT&)>>
      edge_label;

  // Custom edge tooltip extractor.
  std::optional<std::function<std::string(const NodeT&, const NodeT&)>>
      edge_tooltip;

  // Custom node CSS classes (in addition to default classes and "selected").
  std::optional<std::function<std::vector<std::string>(const NodeT&)>>
      node_css_classes;

  // Custom edge CSS classes (in addition to "selected" if on best_path).
  std::optional<
      std::function<std::vector<std::string>(const NodeT&, const NodeT&)>>
      edge_css_classes;

  // Custom node box styles (CSS styles mapped by class name for rect.node-box).
  absl::flat_hash_map<std::string, std::string> node_box_styles;

  // Optional node priority comparator for ordering candidate nodes starting at
  // the same position. Returns true if `a` has higher priority than `b`.
  std::optional<std::function<bool(const NodeT&, const NodeT&)>> node_priority;

  // Optional predicate to determine if a node is allowed. If not set,
  // lattice.IsNodeAllowed(&node) is used.
  std::optional<std::function<bool(const LatticeT&, const NodeT&)>>
      is_node_allowed;
};

template <typename NodeT>
  requires std::derived_from<NodeT, TextLatticeNode>
std::string DefaultNodeLabel(const NodeT& node) {
  return std::string(node.surface());
}

template <typename NodeT>
std::string DefaultNodeTooltip(const NodeT& node) {
  std::string result =
      absl::StrCat("begin: ", node.begin(), " end: ", node.end());
  if constexpr (requires { node.DebugAttributes(&result); }) {
    node.DebugAttributes(&result);
  }
  return result;
}

template <typename LatticeT, typename NodeT>
std::string DefaultNodeTooltip(const LatticeT& lattice, const NodeT& node) {
  return DefaultNodeTooltip(node);
}

namespace lattice_viz_internal {

template <typename LatticeT>
  requires std::derived_from<LatticeT,
                             ReadOnlyTextLattice<typename LatticeT::value_type>>
bool IsLatticeFullyConnected(const LatticeT& lattice) {
  using NodeT = typename LatticeT::value_type;
  return absl::c_all_of(lattice.each_begin_node(/*include_eos=*/true),
                        [&lattice](const NodeT& node) {
                          return lattice.is_fully_connected_left(&node);
                        });
}

void AppendPreamble(
    absl::string_view text, bool is_fully_connected,
    const std::optional<std::string>& show_edge_labels,
    const absl::flat_hash_map<std::string, std::string>& node_box_styles,
    std::string& out);
void AppendNode(uint32_t begin, uint32_t end, absl::string_view label,
                absl::string_view tooltip,
                absl::Span<const std::string> css_classes, std::string& out);
void AppendEdge(uint32_t from, uint32_t to, absl::string_view label,
                absl::string_view tooltip,
                absl::Span<const std::string> css_classes, std::string& out);

}  // namespace lattice_viz_internal

// Converts a TextLattice and its best path to compact JSON format matching the
// <subako-nlp-text-lattice> component schema.
template <typename LatticeT>
  requires std::derived_from<LatticeT,
                             ReadOnlyTextLattice<typename LatticeT::value_type>>
std::string LatticeToVizJson(
    const LatticeT& lattice,
    absl::Span<const typename LatticeT::value_type* const> best_path,
    LatticeToVizOptions<LatticeT> options = {}) {
  using NodeT = typename LatticeT::value_type;

  std::vector<const NodeT*> node_list;
  for (const NodeT& node : lattice.each_begin_node(/*include_eos=*/false)) {
    if (&node == lattice.bos_node() || &node == lattice.eos_node()) continue;
    node_list.push_back(&node);
  }

  std::stable_sort(node_list.begin(), node_list.end(),
                   [&options](const NodeT* a, const NodeT* b) {
                     if (a->begin() != b->begin()) {
                       return a->begin() < b->begin();
                     }
                     int len_a = a->end() - a->begin();
                     int len_b = b->end() - b->begin();
                     if (len_a != len_b) {
                       return len_a > len_b;  // longer first
                     }
                     if (options.node_priority.has_value()) {
                       return (*options.node_priority)(*a, *b);
                     }
                     return false;
                   });

  absl::flat_hash_map<const NodeT*, int> node_index_map;
  for (int idx = 0; idx < static_cast<int>(node_list.size()); ++idx) {
    node_index_map[node_list[idx]] = idx;
  }

  absl::flat_hash_set<const NodeT*> selected_nodes;
  for (const auto* node : best_path) {
    if (node != nullptr) {
      selected_nodes.insert(node);
    }
  }

  absl::flat_hash_set<std::pair<const NodeT*, const NodeT*>> selected_edges;
  for (size_t i = 0; i + 1 < best_path.size(); ++i) {
    if (best_path[i] != nullptr && best_path[i + 1] != nullptr) {
      selected_edges.emplace(best_path[i], best_path[i + 1]);
    }
  }

  const bool is_fully_connected =
      lattice_viz_internal::IsLatticeFullyConnected(lattice);

  const auto is_allowed = [&lattice, &options](const NodeT* n) -> bool {
    if (options.is_node_allowed.has_value()) {
      return (*options.is_node_allowed)(lattice, *n);
    }
    return lattice.IsNodeAllowed(n);
  };

  std::string out;
  out.reserve(4096);
  absl::string_view text = options.text.has_value()
                               ? absl::string_view(*options.text)
                               : lattice.utf8_text();
  lattice_viz_internal::AppendPreamble(text, is_fully_connected,
                                       options.show_edge_labels,
                                       options.node_box_styles, out);

  absl::StrAppend(&out, ",\"nodes\":[");
  for (size_t i = 0; i < node_list.size(); ++i) {
    const auto* node = node_list[i];
    if (i > 0) out += ',';

    std::vector<std::string> css_classes;
    if (!is_allowed(node)) {
      css_classes.push_back("disallowed");
    }
    if (selected_nodes.contains(node)) {
      css_classes.push_back("selected");
    }
    if (options.node_css_classes.has_value()) {
      auto extra = (*options.node_css_classes)(*node);
      for (auto& c : extra) {
        if (!absl::c_linear_search(css_classes, c)) {
          css_classes.push_back(std::move(c));
        }
      }
    }
    lattice_viz_internal::AppendNode(
        node->begin(), node->end(),
        options.node_label.has_value() ? (*options.node_label)(*node)
                                       : subako_nlp::DefaultNodeLabel(*node),
        options.node_tooltip.has_value()
            ? (*options.node_tooltip)(*node)
            : subako_nlp::DefaultNodeTooltip(*node),
        css_classes, out);
  }
  absl::StrAppend(&out, "],\"edges\":[");

  bool first_edge = true;
  for (const NodeT* lnode : node_list) {
    int from_idx = node_index_map[lnode];
    for (const NodeT* rnode : lattice.begin_nodes(lnode->end())) {
      if (rnode == lattice.bos_node() || rnode == lattice.eos_node()) continue;
      if (lnode == rnode) continue;
      if (!lattice.has_edge(lnode, rnode)) continue;
      auto r_it = node_index_map.find(rnode);
      if (r_it == node_index_map.end()) continue;
      int to_idx = r_it->second;

      std::vector<std::string> edge_classes;
      if (!is_allowed(lnode) || !is_allowed(rnode)) {
        edge_classes.push_back("disallowed");
      }
      if (selected_edges.contains({lnode, rnode})) {
        edge_classes.push_back("selected");
      }
      if (options.edge_css_classes.has_value()) {
        auto extra = (*options.edge_css_classes)(*lnode, *rnode);
        for (auto& c : extra) {
          if (!absl::c_linear_search(edge_classes, c)) {
            edge_classes.push_back(std::move(c));
          }
        }
      }

      std::string label;
      if (options.edge_label.has_value()) {
        label = (*options.edge_label)(*lnode, *rnode);
      }

      std::string tooltip;
      if (options.edge_tooltip.has_value()) {
        tooltip = (*options.edge_tooltip)(*lnode, *rnode);
      }

      if (is_fully_connected && edge_classes.empty() && label.empty() &&
          tooltip.empty()) {
        continue;
      }

      if (!first_edge) out += ',';
      first_edge = false;

      lattice_viz_internal::AppendEdge(from_idx, to_idx, label, tooltip,
                                       edge_classes, out);
    }
  }
  absl::StrAppend(&out, "]}");
  return out;
}

template <typename LatticeT>
  requires std::derived_from<LatticeT,
                             ReadOnlyTextLattice<typename LatticeT::value_type>>
std::string LatticeToVizJson(const LatticeT& lattice,
                             LatticeToVizOptions<LatticeT> options = {}) {
  return LatticeToVizJson(
      lattice, absl::Span<const typename LatticeT::value_type* const>{},
      std::move(options));
}

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_TEXT_LATTICE_LATTICE_VIZ_H_
