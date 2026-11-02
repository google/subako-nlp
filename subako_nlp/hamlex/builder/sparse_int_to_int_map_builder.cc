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

#include "subako_nlp/hamlex/builder/sparse_int_to_int_map_builder.h"

#include <cstdint>
#include <cstring>
#include <utility>

#include "absl/log/check.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "flatbuffers/vector.h"
#include "gloop/util/coding/elias_fano/coding.h"
#include "gloop/util/coding/elias_fano/options.h"
#include "gloop/util/gtl/unique_array.h"
#include "subako_nlp/hamlex/builder/shrunk_array_builder.h"
#include "subako_nlp/hamlex/sparse_int_to_int_map.lite.fbs.h"

namespace subako_nlp::hamlex {

// Builds a `SparseIntToIntMap` from a span of unique key-value pairs ordered
// by the key (smallest first).
SparseIntToIntMapBuilderResult BuildSparseIntToIntMapFromSorted(
    absl::Span<const std::pair<uint64_t, uint64_t>> sorted_pairs) {
  // Index both `IteratorAt` (ONES) and `LowerBound` (ZEROS).
  elias_fano::Encoder2 keys_encoder(static_cast<elias_fano::Options::Index>(
      elias_fano::Options::ONES | elias_fano::Options::ZEROS));

  ShrunkArrayBuilder values_builder;
  values_builder.Reserve(sorted_pairs.size());

  for (const auto [key, value] : sorted_pairs) {
    CHECK(keys_encoder.Append(key));
    values_builder.Add(value);
  }
  absl::string_view encoded_keys = keys_encoder.Finalize();

  auto keys_buffer =
      gtl::MakeUniqueArrayForOverwrite<char>(encoded_keys.size());
  std::memcpy(keys_buffer.data(), encoded_keys.data(), encoded_keys.size());

  return SparseIntToIntMapBuilderResult(std::move(keys_buffer),
                                        std::move(values_builder).Build());
}

flatbuffers::Offset<SparseIntToIntMapFb>
SparseIntToIntMapBuilderResult::ToFlatBuffer(
    flatbuffers::FlatBufferBuilder& fbb) const {
  fbb.ForceVectorAlignment(keys_size_, sizeof(std::uint8_t), 8);
  const flatbuffers::Offset<flatbuffers::Vector<uint8_t>> keys_fb =
      fbb.CreateVector(
          reinterpret_cast<const std::uint8_t*>(keys_buffer_.data()),
          keys_size_);
  return CreateSparseIntToIntMapFb(fbb, keys_fb, values_.ToFlatBuffer(fbb));
}

}  // namespace subako_nlp::hamlex
