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

#include "subako_nlp/flatbuffers/flatbuffers_build.h"

#include <cstddef>
#include <cstdint>

#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "flatbuffers/vector.h"

namespace subako_nlp {

flatbuffers::Offset<flatbuffers::Vector<std::uint8_t>> CreateVectorFromVector(
    const flatbuffers::Vector<std::uint8_t>* vec,
    flatbuffers::FlatBufferBuilder* fbb, std::size_t alignment) {
  fbb->ForceVectorAlignment(vec->size(), sizeof(std::uint8_t), alignment);
  return fbb->CreateVector(vec->data(), vec->size());
}

flatbuffers::Offset<flatbuffers::Vector<std::uint16_t>> CreateVectorFromVector(
    const flatbuffers::Vector<std::uint16_t>* vec,
    flatbuffers::FlatBufferBuilder* fbb) {
  return fbb->CreateVector(vec->data(), vec->size());
}

flatbuffers::Offset<flatbuffers::Vector<float>> CreateVectorFromVector(
    const flatbuffers::Vector<float>* vec,
    flatbuffers::FlatBufferBuilder* fbb) {
  return fbb->CreateVector(vec->data(), vec->size());
}

flatbuffers::Offset<flatbuffers::Vector<std::uint8_t>>
CreateVectorFromFlatBufferBuilder(
    const flatbuffers::FlatBufferBuilder& nested_fbb,
    flatbuffers::FlatBufferBuilder* fbb) {
  fbb->ForceVectorAlignment(nested_fbb.GetSize(), sizeof(std::uint8_t),
                            nested_fbb.GetBufferMinAlignment());
  return fbb->CreateVector(nested_fbb.GetBufferPointer(), nested_fbb.GetSize());
}

}  // namespace subako_nlp
