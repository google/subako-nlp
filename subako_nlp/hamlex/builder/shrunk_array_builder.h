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

#ifndef SUBAKO_NLP_HAMLEX_BUILDER_SHRUNK_ARRAY_BUILDER_H_
#define SUBAKO_NLP_HAMLEX_BUILDER_SHRUNK_ARRAY_BUILDER_H_

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "absl/types/span.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "flatbuffers/flatbuffers.h"
#include "subako_nlp/hamlex/decoders/shrunk_array.lite.fbs.h"

namespace subako_nlp::hamlex {

// See gloop/util/coding/shrunk-array.h
enum class ShrunkArrayComplexity {
  kZerosMsb = 1,
  kZeroSkewedWithRepeats = 2,
  kRepeatsFrequency = 3,
  kTryAll = 4,
};

class ShrunkArrayBuilderResult {
 public:
  flatbuffers::Offset<ShrunkArrayFb> ToFlatBuffer(
      flatbuffers::FlatBufferBuilder& fbb,
      ShrunkArrayComplexity complexity = ShrunkArrayComplexity::kTryAll) const;

 private:
  explicit ShrunkArrayBuilderResult(std::vector<std::uint64_t>&& values)
      : values_(std::move(values)) {}

  std::vector<std::uint64_t> values_;
  friend class ShrunkArrayBuilder;
};

flatbuffers::Offset<ShrunkArrayFb> BuildShrunkArrayFlatBuffer(
    flatbuffers::FlatBufferBuilder& fbb, absl::Span<const std::uint64_t> values,
    ShrunkArrayComplexity complexity = ShrunkArrayComplexity::kTryAll);

// Builder for `ShrunkArrayFb`.
class ShrunkArrayBuilder {
 public:
  void Add(std::uint64_t value) { values_.push_back(value); }
  void Reserve(std::size_t size) { values_.reserve(size); }

  ShrunkArrayBuilderResult Build() && {
    return ShrunkArrayBuilderResult{std::move(values_)};
  }

 private:
  std::vector<std::uint64_t> values_;
};

}  // namespace subako_nlp::hamlex

#endif  // SUBAKO_NLP_HAMLEX_BUILDER_SHRUNK_ARRAY_BUILDER_H_
