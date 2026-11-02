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

#ifndef SUBAKO_NLP_HAMLEX_BUILDER_SPARSE_INT_TO_INT_MAP_BUILDER_H_
#define SUBAKO_NLP_HAMLEX_BUILDER_SPARSE_INT_TO_INT_MAP_BUILDER_H_

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/types/span.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "flatbuffers/flatbuffers.h"
#include "gloop/util/gtl/unique_array.h"
#include "subako_nlp/hamlex/builder/shrunk_array_builder.h"
#include "subako_nlp/hamlex/sparse_int_to_int_map.lite.fbs.h"

namespace subako_nlp::hamlex {

class SparseIntToIntMapBuilderResult {
 public:
  flatbuffers::Offset<SparseIntToIntMapFb> ToFlatBuffer(
      flatbuffers::FlatBufferBuilder& fbb) const;

 private:
  SparseIntToIntMapBuilderResult(gtl::UniqueArray<char> keys_buffer,
                                 ShrunkArrayBuilderResult&& values)
      : keys_buffer_(std::move(keys_buffer)),
        keys_size_(keys_buffer_.size()),
        values_(std::move(values)) {}

  gtl::UniqueArray<char> keys_buffer_;
  std::size_t keys_size_;
  ShrunkArrayBuilderResult values_;

  friend SparseIntToIntMapBuilderResult BuildSparseIntToIntMapFromSorted(
      absl::Span<const std::pair<uint64_t, uint64_t>> sorted_pairs);
};

// Builds a `SparseIntToIntMap` from a span of unique key-value pairs ordered
// by the key (smallest first).
SparseIntToIntMapBuilderResult BuildSparseIntToIntMapFromSorted(
    absl::Span<const std::pair<uint64_t, uint64_t>> sorted_pairs);

template <typename ContainerT>
SparseIntToIntMapBuilderResult BuildSparseIntToIntMap(
    const ContainerT& key_value_pairs) {
  std::vector<std::pair<uint64_t, uint64_t>> sorted_pairs(
      std::begin(key_value_pairs), std::end(key_value_pairs));
  absl::c_sort(sorted_pairs);
  return BuildSparseIntToIntMapFromSorted(sorted_pairs);
}

}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_BUILDER_SPARSE_INT_TO_INT_MAP_BUILDER_H_
