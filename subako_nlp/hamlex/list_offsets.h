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

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "flatbuffers/flatbuffers.h"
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
  static absl::StatusOr<ListOffsets> From(absl::string_view elias_fano_data);

  // `elias_fano_data` must not be null and must outlive the result.
  static absl::StatusOr<ListOffsets> From(
      const flatbuffers::Vector<uint8_t>* elias_fano_data);

  // Requires: The underlying data of the decoder must outlive this array.
  explicit ListOffsets(elias_fano::Decoder&& decoder)
      : decoder_(std::move(decoder)), end_(decoder.end()) {}

  // Given an element index, returns its corresponding span.
  Span Get(std::uint32_t id) const {
    auto it = decoder_.IteratorAt(id);
    // ++it is guaranteed to exist because there is an extra element for the
    // final offset.
    const std::size_t begin = *it;
    return {begin, static_cast<std::size_t>(*(++it) - begin)};
  }

 private:
  elias_fano::Decoder decoder_;
  elias_fano::Decoder::iterator end_;
};

}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_LIST_OFFSETS_H_
