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

#ifndef SUBAKO_NLP_STRUCTURED_PERCEPTRON_FEATURE_INDEXER_BUILD_H_
#define SUBAKO_NLP_STRUCTURED_PERCEPTRON_FEATURE_INDEXER_BUILD_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "flatbuffers/vector.h"
#include "gloop/strings/numbers.h"
#include "gloop/util/status/ret_check.h"
#include "subako_nlp/structured_perceptron/feature.h"
#include "subako_nlp/structured_perceptron/feature_indexer.lite.fbs.h"

namespace subako_nlp {

flatbuffers::Offset<flatbuffers::Vector<std::uint8_t>> BuildFeatureKeysData(
    const std::vector<IndexedFloatFeature::IndexType>& keys,
    flatbuffers::FlatBufferBuilder* fbb);

// Copies the given `FeatureIndexerData` to the given `FlatBufferBuilder`.
flatbuffers::Offset<FeatureIndexerData> CopyFeatureIndexerData(
    const FeatureIndexerData& data, flatbuffers::FlatBufferBuilder* fbb);

// Copies data.keys().
flatbuffers::Offset<flatbuffers::Vector<std::uint8_t>> CopyFeatureKeysData(
    const FeatureIndexerData& data, flatbuffers::FlatBufferBuilder* fbb);

// Copies data.weights().
flatbuffers::Offset<void> CopyFeatureWeightsData(
    const FeatureIndexerData& data, flatbuffers::FlatBufferBuilder* fbb);

template <typename DebugFeature = std::string>
absl::Status FeatureIndexMapToVectors(
    const absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType>&
        dic,
    const FloatFeatureWeightVector& weight_vector,
    std::vector<uint32_t>& out_keys, FloatFeatureWeightVector& out_weights,
    std::vector<absl::InlinedVector<DebugFeature, 1>>* debug_features_opt =
        nullptr) {
  if (debug_features_opt != nullptr) {
    RET_CHECK_EQ(dic.size(), debug_features_opt->size());
  }

  // Filter out zero weights, sort, and copy.
  std::vector<std::pair<std::uint32_t, float>> nonzero;
  std::vector<std::pair<std::uint32_t, std::size_t>> debug_indices;
  for (const auto [fp, idx] : dic) {
    const float w = weight_vector[idx];
    if (w == 0.0) continue;
    nonzero.emplace_back(fp, w);
    if (debug_features_opt != nullptr) debug_indices.emplace_back(fp, idx);
  }
  absl::c_sort(nonzero);

  // Prune and re-order the debug features.
  if (debug_features_opt != nullptr) {
    absl::c_sort(debug_indices);
    auto& debug_features = *debug_features_opt;
    std::vector<absl::InlinedVector<DebugFeature, 1>> result;
    result.reserve(debug_indices.size());
    for (const auto& [_, idx] : debug_indices) {
      result.push_back(std::move(debug_features[idx]));
    }
    debug_features.resize(debug_indices.size());
    for (std::size_t i = 0; i < debug_indices.size(); ++i)
      debug_features[i] = std::move(result[i]);
  }

  LOG(INFO) << "Exporting " << strings::SimpleItoaWithCommas(nonzero.size())
            << " non-zero weights of "
            << strings::SimpleItoaWithCommas(dic.size());
  out_keys.reserve(nonzero.size());
  out_weights.reserve(nonzero.size());
  for (const auto [k, w] : nonzero) {
    out_keys.push_back(k);
    out_weights.push_back(w);
  }
  return absl::OkStatus();
}

// Requires: `keys` must be sorted in non-decreasing order.
absl::StatusOr<flatbuffers::Offset<FeatureIndexerData>>
BuildFeatureIndexerDataFromVectors(const std::vector<uint32_t>& keys,
                                   const FloatFeatureWeightVector& weights,
                                   FeatureIndexerHashFunction hash_fn,
                                   flatbuffers::FlatBufferBuilder* fbb);

// Builds `FeatureIndexerData` (for use with `FeatureIndexer`).
//
// If `debug_features` are given, they will be re-ordered as per the final
// save order.
//
// `DebugFeature` can be any moveable type.
template <typename DebugFeature = std::string>
absl::StatusOr<flatbuffers::Offset<FeatureIndexerData>> BuildFeatureIndexerData(
    const absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType>&
        dic,
    const FloatFeatureWeightVector& weight_vector,
    FeatureIndexerHashFunction hash_fn, flatbuffers::FlatBufferBuilder* fbb,
    std::vector<absl::InlinedVector<DebugFeature, 1>>* debug_features_opt =
        nullptr) {
  std::vector<uint32_t> keys;
  FloatFeatureWeightVector weights;
  ABSL_RETURN_IF_ERROR(FeatureIndexMapToVectors(dic, weight_vector, keys,
                                                weights, debug_features_opt));
  return BuildFeatureIndexerDataFromVectors(keys, weights, hash_fn, fbb);
}

absl::Status LoadFeatureIndexerData(
    const FeatureIndexerData* feature_indexer_data,
    absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType>& dic,
    FloatFeatureWeightVector& weight_vector,
    FeatureIndexerHashFunction& hash_fn);

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_STRUCTURED_PERCEPTRON_FEATURE_INDEXER_BUILD_H_
