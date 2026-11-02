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

#include "subako_nlp/unicode/grapheme_clusters.h"

#include <cstddef>
#include <vector>

#include "absl/log/check.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "gloop/util/gtl/unique_array.h"
#include "graphemebreak.h"
#include "unibreakbase.h"

namespace subako_nlp {

absl::StatusOr<size_t> CountGraphemeClusters(absl::string_view text) {
  if (text.empty()) return 0;

  std::vector<char> brks(text.size());
  set_graphemebreaks_utf8(reinterpret_cast<const utf8_t*>(text.data()),
                          text.size(), /*lang=*/nullptr, brks.data());

  size_t count = 0;
  for (size_t i = 0; i < text.size(); ++i) {
    if (brks[i] == GRAPHEMEBREAK_BREAK) {
      ++count;
    }
  }
  return count;
}

absl::StatusOr<std::vector<absl::string_view>> SplitGraphemeClusters(
    absl::string_view text) {
  std::vector<absl::string_view> result;
  if (text.empty()) return result;

  std::vector<char> brks(text.size());
  set_graphemebreaks_utf8(reinterpret_cast<const utf8_t*>(text.data()),
                          text.size(), /*lang=*/nullptr, brks.data());

  size_t start = 0;
  for (size_t i = 0; i < text.size(); ++i) {
    if (brks[i] == GRAPHEMEBREAK_BREAK) {
      result.push_back(text.substr(start, i + 1 - start));
      start = i + 1;
    }
  }
  return result;
}

absl::StatusOr<gtl::UniqueArray<bool>> GetGraphemeClusterBoundariesSet(
    absl::string_view text) {
  const size_t length = text.size();
  auto result = gtl::MakeUniqueArray<bool>(length + 1);
  result[0] = true;
  if (text.empty()) return result;

  std::vector<char> brks(length);
  set_graphemebreaks_utf8(reinterpret_cast<const utf8_t*>(text.data()), length,
                          /*lang=*/nullptr, brks.data());

  for (size_t i = 0; i < length; ++i) {
    if (brks[i] == GRAPHEMEBREAK_BREAK) {
      result[i + 1] = true;
    }
  }
  return result;
}

absl::StatusOr<gtl::UniqueArray<bool>> GetGraphemeClusterBoundariesSet(
    absl::string_view text,
    absl::Span<const absl::string_view> grapheme_clusters) {
  const size_t length = text.size();
  auto result = gtl::MakeUniqueArray<bool>(length + 1);
  result[0] = true;
  size_t pos = 0;
  for (const absl::string_view grapheme_cluster : grapheme_clusters) {
    const size_t cluster_size = grapheme_cluster.size();
    DCHECK_LE(pos + cluster_size, length);
    DCHECK_EQ(text.substr(pos, cluster_size), grapheme_cluster);
    pos += cluster_size;
    result[pos] = true;
  }
  DCHECK_EQ(pos, length);
  return result;
}

}  // namespace subako_nlp
