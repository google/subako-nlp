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

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "gloop/util/coding/elias_fano/coding.h"
#include "subako_nlp/hamlex/decoders/shrunk_array_element_decoder.h"
#include "subako_nlp/hamlex/sparse_int_to_int_map.lite.fbs.h"

namespace subako_nlp::hamlex {

// A sparse integer-to-integer map, encoded as an Elias-Fano array of keys
// and a `ShrunkArray` of values.
class SparseIntToIntMap {
 public:
  // Validates `fb` (see `Validate()`) and constructs the map. Safe for
  // untrusted input: a truncated keys/values buffer is rejected here rather
  // than read out of bounds on lookup. `fb` must outlive the result.
  static absl::StatusOr<SparseIntToIntMap> From(const SparseIntToIntMapFb* fb);

  // Like `From()`, but only runs O(1) structural validation (null fields,
  // Elias-Fano key header/minimum size, and `ShrunkArray` decode-key/header
  // bounds). Precondition: `Validate(fb)` has already succeeded for this
  // exact `fb`, or `fb` is trusted. Without that precondition, lookups on a
  // truncated buffer may read out of bounds. `fb` must outlive the result.
  static absl::StatusOr<SparseIntToIntMap> FromPrevalidated(
      const SparseIntToIntMapFb* fb);

  // Validates `fb` thoroughly: runs `elias_fano::Validate()` on `keys` and
  // `ShrunkArrayElementDecoder::Validate()` on `values` for `[0, size())`.
  //
  // Complexity: O(keys bytes) for Elias-Fano validation plus O(1) (non-indexed
  // without lexicon-3 scans), O(size() / 128) (indexed), or O(size())
  // (lexicon-3 scan) for `values`; O(1) extra space.
  static absl::Status Validate(const SparseIntToIntMapFb* fb);

  std::optional<uint64_t> operator[](uint64_t key) const {
    const std::size_t index = key_decoder_.Find(key);
    if (index >= key_decoder_.size()) {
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
