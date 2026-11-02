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

#include "subako_nlp/hamlex/builder/list_offsets_builder.h"

#include <cstdint>
#include <string>
#include <utility>

#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/types/span.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "flatbuffers/vector.h"
#include "gloop/util/coding/elias_fano/coding.h"
#include "gloop/util/coding/elias_fano/options.h"

namespace subako_nlp::hamlex {

ListOffsetsBuilderResult BuildListOffsets(
    absl::Span<const std::uint64_t> offsets) {
  CHECK(absl::c_is_sorted(offsets));

  // Use index for fast IteratorAt.
  elias_fano::Encoder2 ef_encoder(elias_fano::Options::ONES);
  for (const auto& offset : offsets) CHECK(ef_encoder.Append(offset));
  absl::StatusOr<std::string> encoded_data = ef_encoder.FinalizeToStr();
  CHECK_OK(encoded_data);
  return ListOffsetsBuilderResult(*std::move(encoded_data));
}

flatbuffers::Offset<flatbuffers::Vector<uint8_t>>
ListOffsetsBuilderResult::ToFlatBuffer(
    flatbuffers::FlatBufferBuilder& fbb) const {
  fbb.ForceVectorAlignment(buffer_.size(), sizeof(std::uint8_t), 8);
  return fbb.CreateVector(reinterpret_cast<const std::uint8_t*>(buffer_.data()),
                          buffer_.size());
}

}  // namespace subako_nlp::hamlex
