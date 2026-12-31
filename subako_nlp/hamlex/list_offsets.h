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

#ifndef SUBAKO_NLP_HAMLEX_LIST_OFFSETS_H_
#define SUBAKO_NLP_HAMLEX_LIST_OFFSETS_H_

#include <cstddef>
#include <cstdint>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "flatbuffers/vector.h"
#include "gloop/util/coding/elias_fano/coding.h"

namespace subako_nlp::hamlex {

// Provides pairs of `{begin, size}` based on an Elias-Fano encoded list of
// offsets.
//
// The list of offsets must contain an offset for each element plus an
// additional offset after the last element.
//
// Example:
//   offsets: {0, 3, 10}
//   Get(1) => {3, 7}
class ListOffsets {
 public:
  struct Span {
    std::size_t begin;
    std::size_t size;
  };

  // `elias_fano_data` must outlive the result.
  //
  // Complexity: O(1) time and space; validates the Elias-Fano header (including
  // the `ONES` skip index when `bits() > kMaxBitsNoIndex`) and minimum encoded
  // size without scanning bitvectors or index tables. Call `Validate()` for
  // full linear validation of untrusted payloads.
  static absl::StatusOr<ListOffsets> From(absl::string_view elias_fano_data);

  // `elias_fano_data` must outlive the result. Returns InvalidArgumentError if
  // `elias_fano_data` is null or has an invalid Elias-Fano header/size.
  //
  // Complexity: O(1) time and space. Call `Validate()` for full linear
  // validation of untrusted payloads.
  static absl::StatusOr<ListOffsets> From(
      const flatbuffers::Vector<uint8_t>* elias_fano_data);

  // Thoroughly validates `elias_fano_data` (including the header checks from
  // `From()` and the required `ONES` skip index when `bits() >
  // kMaxBitsNoIndex`) via `elias_fano::Validate()`.
  //
  // Complexity: O(elias_fano_data.size()) time, O(1) extra space.
  static absl::Status Validate(absl::string_view elias_fano_data);
  static absl::Status Validate(
      const flatbuffers::Vector<uint8_t>* elias_fano_data);

  // Requires: The underlying data of the decoder must outlive this array.
  explicit ListOffsets(elias_fano::Decoder&& decoder)
      : decoder_(std::move(decoder)) {}

  // Given an element index, returns its corresponding span, or `{0, 0}` if
  // `id + 1 >= size()`. Uses `elias_fano::Decoder::RangesAt()` so both
  // endpoints consult the `ONES` skip index on sparse blocks and block
  // boundaries.
  Span Get(std::uint32_t id) const {
    Span span{0, 0};
    decoder_.RangesAt(
        absl::MakeConstSpan(&id, 1),
        [&](std::uint32_t, std::uint64_t begin, std::uint64_t end) {
          span = {static_cast<std::size_t>(begin),
                  static_cast<std::size_t>(end - begin)};
        });
    return span;
  }

  // Returns the number of stored offsets (element count + 1).
  std::uint32_t size() const { return decoder_.size(); }

  // Returns the maximum offset encoded in the Elias-Fano array.
  std::uint64_t max_value() const { return decoder_.options().max_value(); }

 private:
  elias_fano::Decoder decoder_;
};

}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_LIST_OFFSETS_H_
