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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "subako_nlp/json/json_escape.h"

namespace subako_nlp {
namespace lattice_viz_internal {

void AppendPreamble(
    absl::string_view text, bool is_fully_connected,
    const std::optional<std::string>& show_edge_labels,
    const absl::flat_hash_map<std::string, std::string>& node_box_styles,
    std::string& out) {
  absl::StrAppend(&out, "{\"lattice\":{\"text\":\"", JsonEscape(text), "\"");
  if (is_fully_connected) {
    absl::StrAppend(&out, ",\"fullyConnected\":true");
  }
  if (show_edge_labels.has_value()) {
    absl::StrAppend(&out, ",\"showEdgeLabels\":\"",
                    JsonEscape(*show_edge_labels), "\"");
  }
  if (!node_box_styles.empty()) {
    absl::StrAppend(&out, ",\"nodeBoxStyles\":{");
    std::vector<std::string> keys;
    keys.reserve(node_box_styles.size());
    for (const auto& [k, _] : node_box_styles) {
      keys.push_back(k);
    }
    std::sort(keys.begin(), keys.end());
    for (size_t i = 0; i < keys.size(); ++i) {
      if (i > 0) out += ',';
      const auto& k = keys[i];
      const auto& v = node_box_styles.at(k);
      absl::StrAppend(&out, "\"", JsonEscape(k), "\":\"", JsonEscape(v), "\"");
    }
    absl::StrAppend(&out, "}");
  }
  absl::StrAppend(&out, "}");
}

void AppendNode(uint32_t begin, uint32_t end, absl::string_view label,
                absl::string_view tooltip,
                absl::Span<const std::string> css_classes, std::string& out) {
  absl::StrAppend(&out, "{\"begin\":", begin, ",\"end\":", end);
  absl::StrAppend(&out, ",\"label\":\"", JsonEscape(label), "\"");
  if (!tooltip.empty()) {
    absl::StrAppend(&out, ",\"tooltip\":\"", JsonEscape(tooltip), "\"");
  }

  if (!css_classes.empty()) {
    absl::StrAppend(&out, ",\"cssClasses\":[");
    for (size_t c_idx = 0; c_idx < css_classes.size(); ++c_idx) {
      if (c_idx > 0) out += ',';
      absl::StrAppend(&out, "\"", JsonEscape(css_classes[c_idx]), "\"");
    }
    absl::StrAppend(&out, "]");
  }
  absl::StrAppend(&out, "}");
}

void AppendEdge(uint32_t from, uint32_t to, absl::string_view label,
                absl::string_view tooltip,
                absl::Span<const std::string> css_classes, std::string& out) {
  absl::StrAppend(&out, "{\"from\":", from, ",\"to\":", to);
  if (!label.empty()) {
    absl::StrAppend(&out, ",\"label\":\"", JsonEscape(label), "\"");
  }
  if (!tooltip.empty()) {
    absl::StrAppend(&out, ",\"tooltip\":\"", JsonEscape(tooltip), "\"");
  }
  if (!css_classes.empty()) {
    absl::StrAppend(&out, ",\"cssClasses\":[");
    for (size_t c_idx = 0; c_idx < css_classes.size(); ++c_idx) {
      if (c_idx > 0) out += ',';
      absl::StrAppend(&out, "\"", JsonEscape(css_classes[c_idx]), "\"");
    }
    absl::StrAppend(&out, "]");
  }
  absl::StrAppend(&out, "}");
}

}  // namespace lattice_viz_internal
}  // namespace subako_nlp
