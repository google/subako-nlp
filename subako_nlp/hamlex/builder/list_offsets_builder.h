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

#ifndef SUBAKO_NLP_HAMLEX_BUILDER_LIST_OFFSETS_BUILDER_H_
#define SUBAKO_NLP_HAMLEX_BUILDER_LIST_OFFSETS_BUILDER_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "flatbuffers/flatbuffers.h"
#include "flatbuffers/vector.h"

namespace subako_nlp::hamlex {

class ListOffsetsBuilderResult {
 public:
  flatbuffers::Offset<flatbuffers::Vector<uint8_t>> ToFlatBuffer(
      flatbuffers::FlatBufferBuilder& fbb) const;

  absl::string_view data() const { return buffer_; }

 private:
  explicit ListOffsetsBuilderResult(std::string buffer)
      : buffer_(std::move(buffer)) {}

  std::string buffer_;

  friend ListOffsetsBuilderResult BuildListOffsets(
      absl::Span<const std::uint64_t> offsets);
};

ListOffsetsBuilderResult BuildListOffsets(
    absl::Span<const std::uint64_t> offsets);

template <typename ContainerT>
ListOffsetsBuilderResult BuildListOffsetsFromStrings(
    const ContainerT& strings) {
  std::vector<std::uint64_t> offsets;
  offsets.reserve(strings.size() + 1);
  std::uint64_t offset = 0;
  for (const auto& str : strings) {
    offsets.push_back(offset);
    offset += str.size();
  }
  offsets.push_back(offset);
  return BuildListOffsets(offsets);
}

}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_BUILDER_LIST_OFFSETS_BUILDER_H_
