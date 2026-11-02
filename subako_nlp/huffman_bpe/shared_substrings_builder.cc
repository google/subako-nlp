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

#include "subako_nlp/huffman_bpe/shared_substrings_builder.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "absl/strings/string_view.h"

namespace subako_nlp {

std::uint32_t SharedSubstringsBuilder::Add(absl::string_view value) {
  if (const auto found = Get(value); found.has_value()) {
    return *found;
  }

  const std::size_t offset = out_->size();
  out_->append(value.data(), value.size());

  {
    const int end = std::max<int>(0, offset - max_prefix_len_ + 1);
    absl::string_view suffix(out_->data() + end, out_->size() - end);

    for (int i = 0; i < suffix.size() - 1; ++i) {
      const char* begin = suffix.data() + i;
      for (int n = 1; n <= max_prefix_len_; ++n) {
        if (i + n >= suffix.size()) break;
        const absl::string_view q(begin, n);
        if (n == max_prefix_len_) prefix_cache_[q].emplace_back(end + i);
        exact_cache_.emplace(q, end + i);
      }
    }
  }

  exact_cache_.emplace(value, offset);

  return offset;
}

}  // namespace subako_nlp
