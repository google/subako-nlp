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

#ifndef SUBAKO_NLP_STRUCTURED_PERCEPTRON_FEATURE_INDEXER_QUANTIZE_H_
#define SUBAKO_NLP_STRUCTURED_PERCEPTRON_FEATURE_INDEXER_QUANTIZE_H_

#include <cstdint>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "subako_nlp/structured_perceptron/feature_indexer.lite.fbs.h"
#include "subako_nlp/structured_perceptron/trainer/quantize_weights.h"

namespace subako_nlp {

absl::StatusOr<flatbuffers::Offset<FeatureIndexerData>>
QuantizeFeatureIndexerData(const FeatureIndexerData* data,
                           quantization::QuantizationType quantization_type,
                           flatbuffers::FlatBufferBuilder& fbb);

// TODO: Remove once callers migrate to FlatBufferBuilder&.
absl::StatusOr<flatbuffers::Offset<FeatureIndexerData>>
QuantizeFeatureIndexerData(const FeatureIndexerData* data,
                           quantization::QuantizationType quantization_type,
                           flatbuffers::FlatBufferBuilder* fbb);

absl::StatusOr<flatbuffers::Offset<FeatureIndexerData>>
BuildQuantizedFeatureIndexerData(
    const std::vector<uint32_t>& keys,
    quantization::QuantizationType quantization_type,
    absl::Span<const uint32_t> quantized_weights,
    const std::vector<float>& codebook, FeatureIndexerHashFunction hash_fn,
    flatbuffers::FlatBufferBuilder& fbb);

// TODO: Remove once callers migrate to FlatBufferBuilder&.
absl::StatusOr<flatbuffers::Offset<FeatureIndexerData>>
BuildQuantizedFeatureIndexerData(
    const std::vector<uint32_t>& keys,
    quantization::QuantizationType quantization_type,
    absl::Span<const uint32_t> quantized_weights,
    const std::vector<float>& codebook, FeatureIndexerHashFunction hash_fn,
    flatbuffers::FlatBufferBuilder* fbb);

absl::StatusOr<std::pair<FeatureWeightsData, flatbuffers::Offset<void>>>
BuildQuantizedFeatureWeightsData(
    quantization::QuantizationType quantization_type,
    absl::Span<const uint32_t> quantized_weights,
    const std::vector<float>& codebook, flatbuffers::FlatBufferBuilder& fbb);

// TODO: Remove once callers migrate to FlatBufferBuilder&.
absl::StatusOr<std::pair<FeatureWeightsData, flatbuffers::Offset<void>>>
BuildQuantizedFeatureWeightsData(
    quantization::QuantizationType quantization_type,
    absl::Span<const uint32_t> quantized_weights,
    const std::vector<float>& codebook, flatbuffers::FlatBufferBuilder* fbb);

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_STRUCTURED_PERCEPTRON_FEATURE_INDEXER_QUANTIZE_H_
