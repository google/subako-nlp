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

#ifndef SUBAKO_NLP_HUFFMAN_BPE_SHARED_SUBSTRINGS_BUILDER_H_
#define SUBAKO_NLP_HUFFMAN_BPE_SHARED_SUBSTRINGS_BUILDER_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/strings/match.h"
#include "absl/strings/string_view.h"

namespace subako_nlp {

// LZ77-ish string cache, which stores the set of strings efficiently by sharing
// the same strings. The final encoded string is stored into `feature`.
//
// TODO: Explain the algorithm in more detail.
class SharedSubstringsBuilder {
 public:
  // TODO: Document max_prefix_len.
  SharedSubstringsBuilder(int max_prefix_len, std::string* out)
      : max_prefix_len_(max_prefix_len), out_(out) {}

  // Returns the offset of the start of `value` in the `out` string.
  // if `out_` contains the same string as a substring,
  // returns the pointer to this substring. Otherwise, appends the `value`
  // to `out_`.
  //
  // NB: To get the best compression, call `Add` with longer strings first!
  // Longer strings will more likely be reused by shorter strings.
  std::uint32_t Add(absl::string_view value);

  // Returns the offset of the start of `value` in the `out` string
  // if the given string was previously added via `Add`.
  std::optional<std::uint32_t> Get(absl::string_view value) const {
    if (value.size() <= max_prefix_len_) {
      // The exact cache may only contain short values.
      if (const auto it = exact_cache_.find(value); it != exact_cache_.end()) {
        return it->second;
      }
    } else {
      // A long value may be a prefix of some value already in the prefix cache.
      if (const auto it = prefix_cache_.find(value.substr(0, max_prefix_len_));
          it != prefix_cache_.end()) {
        for (const std::uint32_t pos : it->second) {  // position list.
          absl::string_view out_prefix(out_->data() + pos, out_->size() - pos);
          if (absl::StartsWith(out_prefix, value)) return pos;
        }
      }
    }
    return std::nullopt;
  }

 private:
  int max_prefix_len_;

  // if `value` is longer than `max_prefix_len_`, we only store the occurrences
  // of the prefix, and finds the substring with linear search.
  absl::flat_hash_map<std::string, absl::InlinedVector<std::uint32_t, 3>>
      prefix_cache_;
  absl::flat_hash_map<std::string, std::uint32_t> exact_cache_;
  std::string* out_ = nullptr;
};

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_HUFFMAN_BPE_SHARED_SUBSTRINGS_BUILDER_H_
