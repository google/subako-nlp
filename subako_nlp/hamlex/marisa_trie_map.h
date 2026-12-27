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

#ifndef SUBAKO_NLP_HAMLEX_MARISA_TRIE_MAP_H_
#define SUBAKO_NLP_HAMLEX_MARISA_TRIE_MAP_H_

#include <cstddef>
#include <cstdint>

#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "marisa/trie.h"

namespace subako_nlp::hamlex {

#ifdef __ANDROID__
// On Android, it isn't possible to guarantee 8-byte alignment for data loaded
// from assets, so we need to accept 4-byte alignment in that case. All Android
// CPUs support unaligned reads, so it's fine.
inline constexpr std::size_t kRequiredMarisaTrieAlignment = 4;
#else
inline constexpr std::size_t kRequiredMarisaTrieAlignment = 8;
#endif

// Validates `data` (non-empty, properly aligned, bounded nesting depth <=
// `MARISA_MAX_NUM_TRIES`, non-degenerate sections/cache, and valid header and
// config flags) and maps it into a `marisa::Trie`, catching any exceptions
// thrown by `marisa::Trie::map` and returning `absl::InvalidArgumentError` (or
// `absl::ResourceExhaustedError` on allocation failure) instead of terminating
// callers compiled with `-fno-exceptions`.
//
// Note: This validates the header, nesting depth, section bounds, non-empty
// required sections, power-of-two cache sizes, and config flags; it does not
// scan internal bitvector bits or cache entries.
//
// Complexity: O(num_trie_levels) time (capped at `MARISA_MAX_NUM_TRIES` = 127)
// and O(num_trie_levels) extra space; maps section pointers without copying or
// scanning trie keys.
//
// Requires: `data` must outlive the returned `marisa::Trie`.
absl::StatusOr<marisa::Trie> MapMarisaTrie(absl::Span<const std::uint8_t> data);

}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_MARISA_TRIE_MAP_H_
