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

#include "subako_nlp/structured_perceptron/feature_indexer_quantize.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "gloop/util/status/ret_check.h"
#include "subako_nlp/structured_perceptron/feature.h"
#include "subako_nlp/structured_perceptron/feature_indexer.h"
#include "subako_nlp/structured_perceptron/feature_indexer.lite.fbs.h"
#include "subako_nlp/structured_perceptron/feature_indexer_build.h"
#include "subako_nlp/structured_perceptron/trainer/quantize_weights.h"

namespace subako_nlp {

absl::StatusOr<std::pair<FeatureWeightsData, flatbuffers::Offset<void>>>
BuildQuantizedFeatureWeightsData(
    quantization::QuantizationType quantization_type,
    absl::Span<const uint32_t> quantized_weights,
    const std::vector<float>& codebook, flatbuffers::FlatBufferBuilder& fbb) {
  const auto fb_codebook = fbb.CreateVector(codebook);
  if (quantization_type == quantization::QuantizationType::FIXED8) {
    RET_CHECK_LE(codebook.size(), 1u << 8);
    const auto fb_weights_index = fbb.CreateVector<std::uint8_t>(
        quantized_weights.size(),
        [&, quantized_weights](std::size_t i) -> std::uint8_t {
          return quantized_weights[i];
        });
    return std::make_pair(
        FeatureWeightsData::FeatureWeightsQuantizedFixed8,
        CreateFeatureWeightsQuantizedFixed8(fbb, fb_codebook, fb_weights_index)
            .Union());
  }
  if (quantization_type == quantization::QuantizationType::FIXED16) {
    RET_CHECK_LE(codebook.size(), 1u << 16);
    const auto fb_weights_index = fbb.CreateVector<std::uint16_t>(
        quantized_weights.size(),
        [&, quantized_weights](std::size_t i) -> std::uint16_t {
          return quantized_weights[i];
        });
    return std::make_pair(
        FeatureWeightsData::FeatureWeightsQuantizedFixed16,
        CreateFeatureWeightsQuantizedFixed16(fbb, fb_codebook, fb_weights_index)
            .Union());
  }
  return absl::InvalidArgumentError("Invalid quantization type");
}

absl::StatusOr<std::pair<FeatureWeightsData, flatbuffers::Offset<void>>>
BuildQuantizedFeatureWeightsData(
    quantization::QuantizationType quantization_type,
    absl::Span<const uint32_t> quantized_weights,
    const std::vector<float>& codebook, flatbuffers::FlatBufferBuilder* fbb) {
  RET_CHECK_NE(fbb, nullptr);
  return BuildQuantizedFeatureWeightsData(quantization_type, quantized_weights,
                                          codebook, *fbb);
}

absl::StatusOr<flatbuffers::Offset<FeatureIndexerData>>
BuildQuantizedFeatureIndexerData(
    const std::vector<uint32_t>& keys,
    quantization::QuantizationType quantization_type,
    absl::Span<const uint32_t> quantized_weights,
    const std::vector<float>& codebook, FeatureIndexerHashFunction hash_fn,
    flatbuffers::FlatBufferBuilder& fbb) {
  ABSL_ASSIGN_OR_RETURN(
      (auto [fb_weights_type, fb_weights]),
      BuildQuantizedFeatureWeightsData(quantization_type, quantized_weights,
                                       codebook, fbb));
  const auto fb_keys = BuildFeatureKeysData(keys, fbb);
  return CreateFeatureIndexerData(fbb, fb_keys, fb_weights_type, fb_weights,
                                  hash_fn);
}

absl::StatusOr<flatbuffers::Offset<FeatureIndexerData>>
BuildQuantizedFeatureIndexerData(
    const std::vector<uint32_t>& keys,
    quantization::QuantizationType quantization_type,
    absl::Span<const uint32_t> quantized_weights,
    const std::vector<float>& codebook, FeatureIndexerHashFunction hash_fn,
    flatbuffers::FlatBufferBuilder* fbb) {
  RET_CHECK_NE(fbb, nullptr);
  return BuildQuantizedFeatureIndexerData(
      keys, quantization_type, quantized_weights, codebook, hash_fn, *fbb);
}

absl::StatusOr<flatbuffers::Offset<FeatureIndexerData>>
QuantizeFeatureIndexerData(const FeatureIndexerData* data,
                           quantization::QuantizationType quantization_type,
                           flatbuffers::FlatBufferBuilder& fbb) {
  RET_CHECK_NE(data, nullptr);
  const auto fi = FeatureIndexer::New(data);
  ABSL_RETURN_IF_ERROR(fi->status());
  FloatFeatureWeightVector weights;
  ABSL_RETURN_IF_ERROR(fi->ExportWeights(&weights));

  std::vector<std::uint32_t> quantized_weights;
  std::vector<float> codebook;
  ABSL_RETURN_IF_ERROR(quantization::Quantize(weights, quantization_type,
                                              &quantized_weights, &codebook));
  RET_CHECK_EQ(weights.size(), quantized_weights.size());

  const auto fb_keys = CopyFeatureKeysData(*data, fbb);
  ABSL_ASSIGN_OR_RETURN(
      (auto [fb_weights_type, fb_weights]),
      BuildQuantizedFeatureWeightsData(quantization_type, quantized_weights,
                                       codebook, fbb));
  const auto fb_cache = CopyFeatureLookupCache(*data, fbb);
  return CreateFeatureIndexerData(fbb, fb_keys, fb_weights_type, fb_weights,
                                  data->hash_fn(), fb_cache);
}

absl::StatusOr<flatbuffers::Offset<FeatureIndexerData>>
QuantizeFeatureIndexerData(const FeatureIndexerData* data,
                           quantization::QuantizationType quantization_type,
                           flatbuffers::FlatBufferBuilder* fbb) {
  RET_CHECK_NE(fbb, nullptr);
  return QuantizeFeatureIndexerData(data, quantization_type, *fbb);
}

}  // namespace subako_nlp
