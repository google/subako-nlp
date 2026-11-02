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

#ifndef SUBAKO_NLP_FLATBUFFERS_FLATBUFFERS_BUILD_H_
#define SUBAKO_NLP_FLATBUFFERS_FLATBUFFERS_BUILD_H_

#include <cstddef>
#include <cstdint>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "flatbuffers/flatbuffers.h"
#include "flatbuffers/vector.h"

namespace subako_nlp {

flatbuffers::Offset<flatbuffers::Vector<std::uint8_t>> CreateVectorFromVector(
    const flatbuffers::Vector<std::uint8_t>* vec,
    flatbuffers::FlatBufferBuilder* fbb, std::size_t alignment = 8);

flatbuffers::Offset<flatbuffers::Vector<uint16_t>> CreateVectorFromVector(
    const flatbuffers::Vector<std::uint16_t>* vec,
    flatbuffers::FlatBufferBuilder* fbb);

flatbuffers::Offset<flatbuffers::Vector<float>> CreateVectorFromVector(
    const flatbuffers::Vector<float>* vec, flatbuffers::FlatBufferBuilder* fbb);

flatbuffers::Offset<flatbuffers::Vector<std::uint8_t>>
CreateVectorFromFlatBufferBuilder(
    const flatbuffers::FlatBufferBuilder& nested_fbb,
    flatbuffers::FlatBufferBuilder* fbb);

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_FLATBUFFERS_FLATBUFFERS_BUILD_H_
