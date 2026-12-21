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

#ifndef SUBAKO_NLP_HAMLEX_BUILDER_SMALL_STRING_VECTOR_BUILDER_H_
#define SUBAKO_NLP_HAMLEX_BUILDER_SMALL_STRING_VECTOR_BUILDER_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/status_builder.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/escaping.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "gloop/util/status/ret_check.h"
#include "subako_nlp/hamlex/decoders/small_string_vector.lite.fbs.h"

namespace subako_nlp::hamlex {

class SmallStringVectorBuilder;

// `SmallStringVectorData` contains the data for serializing a
// `SmallStringVectorFb`.
class SmallStringVectorData {
 public:
  // The number of elements in this vector.
  std::size_t size() const { return offsets_.size() - 1; }

  flatbuffers::Offset<SmallStringVectorFb> ToFlatBuffer(
      flatbuffers::FlatBufferBuilder& fbb) const {
    const auto offsets = fbb.CreateVector(offsets_.data(), offsets_.size());
    const auto elements = fbb.CreateVector(
        reinterpret_cast<const std::uint8_t*>(concatenated_elements_.data()),
        concatenated_elements_.size());
    return CreateSmallStringVectorFb(fbb, offsets, elements);
  }

 private:
  SmallStringVectorData(std::vector<std::uint16_t> offsets,
                        std::string concatenated_elements)
      : offsets_(std::move(offsets)),
        concatenated_elements_(std::move(concatenated_elements)) {}

  std::vector<std::uint16_t> offsets_;
  std::string concatenated_elements_;

  friend class SmallStringVectorBuilder;
};

// Builds `SmallStringVectorData`.
class SmallStringVectorBuilder {
 public:
  SmallStringVectorBuilder() = default;
  explicit SmallStringVectorBuilder(std::vector<std::string>&& elements)
      : elements_(std::move(elements)) {}
  explicit SmallStringVectorBuilder(absl::Span<std::string> elements)
      : elements_(elements.begin(), elements.end()) {}

  void Add(std::string&& value) { elements_.push_back(std::move(value)); }

  void Add(absl::string_view value) { elements_.push_back(std::string(value)); }

  absl::StatusOr<SmallStringVectorData> Build() && {
    std::vector<std::uint16_t> offsets;
    offsets.reserve(elements_.size() + 1);
    std::size_t current_offset = 0;
    for (const std::string& element : elements_) {
      offsets.push_back(current_offset);
      current_offset += element.size();
    }
    RET_CHECK_LE(current_offset, 65535) << "Maximum data size exceeded";
    offsets.push_back(current_offset);
    return SmallStringVectorData(std::move(offsets),
                                 absl::StrJoin(elements_, ""));
  }

 private:
  std::vector<std::string> elements_;
};

// `SmallStringSetData` contains the data for serializing a
// `SmallStringVectorFb` and for looking up the value's index.
class SmallStringSetData {
 public:
  absl::StatusOr<std::size_t> Get(absl::string_view element) const {
    const auto it = element_to_index_.find(element);
    if (it == element_to_index_.end()) {
      return absl::StatusBuilder(absl::StatusCode::kInvalidArgument)
             << "String [" << absl::CHexEscape(element)
             << "] not found. Did you call SmallStringSetData::Add for "
                "it?";
    }
    return it->second;
  }

  // The number of elements in this set.
  std::size_t size() const { return data_.size(); }

  flatbuffers::Offset<SmallStringVectorFb> ToFlatBuffer(
      flatbuffers::FlatBufferBuilder& fbb) const {
    return data_.ToFlatBuffer(fbb);
  }

 private:
  SmallStringSetData(
      SmallStringVectorData&& data,
      absl::flat_hash_map<std::string, std::size_t>&& element_to_index)
      : data_(std::move(data)),
        element_to_index_(std::move(element_to_index)) {}
  SmallStringVectorData data_;
  absl::flat_hash_map<std::string, std::size_t> element_to_index_;
  friend class SmallStringSetBuilder;
};

// A `SmallStringVector`-backed set builder.
class SmallStringSetBuilder {
 public:
  void Add(std::string&& value) { elements_.push_back(std::move(value)); }

  void Add(absl::string_view value) { elements_.push_back(std::string(value)); }

  absl::StatusOr<SmallStringSetData> Build() && {
    absl::c_sort(elements_);
    elements_.erase(std::unique(elements_.begin(), elements_.end()),
                    elements_.end());
    absl::flat_hash_map<std::string, std::size_t> element_to_index;
    element_to_index.reserve(elements_.size());
    std::size_t index = 0;
    for (const std::string& element : elements_) {
      element_to_index.emplace(element, index++);
    }
    ABSL_ASSIGN_OR_RETURN(
        SmallStringVectorData ssv_data,
        SmallStringVectorBuilder{std::move(elements_)}.Build());
    return SmallStringSetData(std::move(ssv_data), std::move(element_to_index));
  }

 private:
  std::vector<std::string> elements_;
};

}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_BUILDER_SMALL_STRING_VECTOR_BUILDER_H_
