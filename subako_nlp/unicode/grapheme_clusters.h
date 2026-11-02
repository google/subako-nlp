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

#ifndef SUBAKO_NLP_UNICODE_GRAPHEME_CLUSTERS_H_
#define SUBAKO_NLP_UNICODE_GRAPHEME_CLUSTERS_H_

#include <cstddef>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "gloop/util/gtl/unique_array.h"

namespace subako_nlp {

absl::StatusOr<size_t> CountGraphemeClusters(absl::string_view text);

// Splits the input UTF-8 string into individual grapheme clusters.
// The returned vector contains string_views referencing substrings of the
// input `text`.
absl::StatusOr<std::vector<absl::string_view>> SplitGraphemeClusters(
    absl::string_view text);

// Returns the set of grapheme cluster boundaries,
// represented as an array of `text.size() + 1` bools.
// The first and last elements of the resulting array are always `true`.
absl::StatusOr<gtl::UniqueArray<bool>> GetGraphemeClusterBoundariesSet(
    absl::string_view text);

// Returns the set of grapheme cluster boundaries based on a pre-split list of
// grapheme clusters that partition the input `text`.
// The `grapheme_clusters` must be a complete partition of `text`, meaning
// they must concatenate to exactly match `text` (both in length and content).
// In debug builds, violations of this contract trigger DCHECK assertion
// failures.
absl::StatusOr<gtl::UniqueArray<bool>> GetGraphemeClusterBoundariesSet(
    absl::string_view text,
    absl::Span<const absl::string_view> grapheme_clusters);

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_UNICODE_GRAPHEME_CLUSTERS_H_
