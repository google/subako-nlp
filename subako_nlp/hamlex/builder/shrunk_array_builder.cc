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

#include "subako_nlp/hamlex/builder/shrunk_array_builder.h"

#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "absl/types/span.h"
#include "flatbuffers/array.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "flatbuffers/vector.h"
#include "gloop/util/coding/shrunk-array.h"
#include "gloop/util/gtl/unique_array.h"
#include "subako_nlp/hamlex/decoders/shrunk_array.lite.fbs.h"

namespace subako_nlp::hamlex {

flatbuffers::Offset<ShrunkArrayFb> BuildShrunkArrayFlatBuffer(
    flatbuffers::FlatBufferBuilder& fbb, absl::Span<const std::uint64_t> values,
    ShrunkArrayComplexity complexity) {
  std::uint64_t decode_key[2];
  std::vector<std::uint64_t> shrunk_vector;

  int best_complexity;
  if (complexity == ShrunkArrayComplexity::kTryAll) {
    std::size_t smallest_size = std::numeric_limits<std::size_t>::max();
    for (int i = 1; i <= 3; ++i) {
      shrunk_vector.clear();
      ShrunkArray::Write(values.data(), values.size(), i, &decode_key[0],
                         &shrunk_vector);
      const std::size_t size = shrunk_vector.size();
      if (size < smallest_size) {
        smallest_size = size;
        best_complexity = i;
      }
    }
  } else {
    best_complexity = static_cast<int>(complexity);
  }

  if (!(complexity == ShrunkArrayComplexity::kTryAll && best_complexity == 3)) {
    shrunk_vector.clear();
    ShrunkArray::Write(values.data(), values.size(), best_complexity,
                       &decode_key[0], &shrunk_vector);
  }

  ShrunkArrayFbKey key;
  // This `const_cast` is OK because the field is non-const.
  std::memcpy(
      const_cast<flatbuffers::Array<std::uint8_t, 2 * sizeof(std::uint64_t)>*>(
          key.data())
          ->data(),
      &decode_key[0], 2 * sizeof(std::uint64_t));

  flatbuffers::Offset<flatbuffers::Vector<std::uint8_t>> shrunk_vector_fb;
  if (!shrunk_vector.empty()) {
    auto shrunk_vector_raw = gtl::MakeUniqueArrayForOverwrite<std::uint8_t>(
        shrunk_vector.size() * sizeof(std::uint64_t));
    std::memcpy(&shrunk_vector_raw[0], &shrunk_vector[0],
                shrunk_vector.size() * sizeof(std::uint64_t));
    shrunk_vector_fb = fbb.CreateVector(
        &shrunk_vector_raw[0], shrunk_vector.size() * sizeof(std::uint64_t));
  }

  return CreateShrunkArrayFb(fbb, &key, shrunk_vector_fb);
}

flatbuffers::Offset<ShrunkArrayFb> ShrunkArrayBuilderResult::ToFlatBuffer(
    flatbuffers::FlatBufferBuilder& fbb,
    ShrunkArrayComplexity complexity) const {
  return BuildShrunkArrayFlatBuffer(fbb, values_, complexity);
}

}  // namespace subako_nlp::hamlex
