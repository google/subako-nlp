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

#ifndef SUBAKO_NLP_HAMLEX_SPARSE_INT_TO_INT_MAP_H_
#define SUBAKO_NLP_HAMLEX_SPARSE_INT_TO_INT_MAP_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>

#include "absl/status/statusor.h"
#include "gloop/util/coding/elias_fano/coding.h"
#include "subako_nlp/hamlex/decoders/shrunk_array_element_decoder.h"
#include "subako_nlp/hamlex/sparse_int_to_int_map.lite.fbs.h"

namespace subako_nlp::hamlex {

// A sparse integer-to-integer map, encoded as an Elias-Fano array of keys
// and a `ShrunkArray` of values.
class SparseIntToIntMap {
 public:
  // `fb` must not be null and must outlive the result.
  static absl::StatusOr<SparseIntToIntMap> From(const SparseIntToIntMapFb* fb);

  std::optional<uint64_t> operator[](uint64_t key) const {
    const uint32_t index = key_decoder_.LowerBound(key);
    if (index >= key_decoder_.size() ||
        *key_decoder_.IteratorAt(index) != key) {
      return std::nullopt;
    }
    return value_decoder_[index];
  }

  std::size_t size() const { return key_decoder_.size(); }

 private:
  SparseIntToIntMap(elias_fano::Decoder&& key_decoder,
                    ShrunkArrayElementDecoder&& value_decoder)
      : key_decoder_(std::move(key_decoder)),
        value_decoder_(std::move(value_decoder)) {}

  elias_fano::Decoder key_decoder_;
  ShrunkArrayElementDecoder value_decoder_;
};

}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_SPARSE_INT_TO_INT_MAP_H_
