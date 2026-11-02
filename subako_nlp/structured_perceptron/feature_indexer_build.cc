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

#include "subako_nlp/structured_perceptron/feature_indexer_build.h"

#include <cstddef>
#include <cstdint>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "flatbuffers/vector.h"
#include "gloop/util/coding/elias_fano/coding.h"
#include "gloop/util/coding/elias_fano/options.h"
#include "gloop/util/status/ret_check.h"
#include "subako_nlp/flatbuffers/flatbuffers_build.h"
#include "subako_nlp/structured_perceptron/feature.h"
#include "subako_nlp/structured_perceptron/feature_indexer.h"
#include "subako_nlp/structured_perceptron/feature_indexer.lite.fbs.h"

namespace subako_nlp {

namespace {
constexpr std::uint8_t kEliasFanoAlignment = 8;
}

flatbuffers::Offset<flatbuffers::Vector<std::uint8_t>> BuildFeatureKeysData(
    const std::vector<IndexedFloatFeature::IndexType>& keys,
    flatbuffers::FlatBufferBuilder* fbb) {
  DCHECK(absl::c_is_sorted(keys));

  // Indexes for both `IteratorAt` and `LowerBound`.
  elias_fano::Encoder2 encoder(static_cast<elias_fano::Options::Index>(
      elias_fano::Options::ZEROS | elias_fano::Options::ONES));
  for (auto key : keys) {
    bool is_sorted = encoder.Append(key);
    DCHECK(is_sorted);
  }
  absl::string_view encoded = encoder.Finalize();
  fbb->ForceVectorAlignment(encoded.size(), sizeof(uint8_t),
                            kEliasFanoAlignment);
  return fbb->CreateVector(reinterpret_cast<const uint8_t*>(encoded.data()),
                           encoded.size());
}

flatbuffers::Offset<flatbuffers::Vector<std::uint8_t>> CopyFeatureKeysData(
    const FeatureIndexerData& data, flatbuffers::FlatBufferBuilder* fbb) {
  return CreateVectorFromVector(data.keys(), fbb, kEliasFanoAlignment);
}

flatbuffers::Offset<void> CopyFeatureWeightsData(
    const FeatureIndexerData& data, flatbuffers::FlatBufferBuilder* fbb) {
  switch (data.weights_type()) {
    case FeatureWeightsData::FeatureWeightsFloats:
      return CreateFeatureWeightsFloats(
                 *fbb,
                 CreateVectorFromVector(
                     data.weights_as_FeatureWeightsFloats()->weights(), fbb))
          .Union();
    case FeatureWeightsData::FeatureWeightsQuantizedFixed8: {
      const auto& weights = *data.weights_as_FeatureWeightsQuantizedFixed8();
      return CreateFeatureWeightsQuantizedFixed8(
                 *fbb, CreateVectorFromVector(weights.codebook(), fbb),
                 CreateVectorFromVector(weights.weight_indices(), fbb,
                                        /*alignment=*/1))
          .Union();
    }
    case FeatureWeightsData::FeatureWeightsQuantizedFixed16: {
      const auto& weights = *data.weights_as_FeatureWeightsQuantizedFixed16();
      return CreateFeatureWeightsQuantizedFixed16(
                 *fbb, CreateVectorFromVector(weights.codebook(), fbb),
                 CreateVectorFromVector(weights.weight_indices(), fbb))
          .Union();
    }
    case FeatureWeightsData::NONE:
      return {0};
  }
}

// Copies the given `FeatureIndexerData` to the given `FlatBufferBuilder`.
flatbuffers::Offset<FeatureIndexerData> CopyFeatureIndexerData(
    const FeatureIndexerData& data, flatbuffers::FlatBufferBuilder* fbb) {
  return CreateFeatureIndexerData(
      *fbb, CopyFeatureKeysData(data, fbb), data.weights_type(),
      CopyFeatureWeightsData(data, fbb), data.hash_fn());
}

absl::StatusOr<flatbuffers::Offset<FeatureIndexerData>>
BuildFeatureIndexerDataFromVectors(const std::vector<uint32_t>& keys,
                                   const FloatFeatureWeightVector& weights,
                                   FeatureIndexerHashFunction hash_fn,
                                   flatbuffers::FlatBufferBuilder* fbb) {
  return CreateFeatureIndexerData(
      *fbb, BuildFeatureKeysData(keys, fbb),
      FeatureWeightsData::FeatureWeightsFloats,
      CreateFeatureWeightsFloats(*fbb, fbb->CreateVector(weights)).Union(),
      hash_fn);
}

absl::Status LoadFeatureIndexerData(
    const FeatureIndexerData* feature_indexer_data,
    absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType>& dic,
    FloatFeatureWeightVector& weight_vector,
    FeatureIndexerHashFunction& hash_fn) {
  dic.clear();
  weight_vector.clear();
  RET_CHECK_NE(feature_indexer_data, nullptr);

  hash_fn = feature_indexer_data->hash_fn();

  const auto* keys_data = feature_indexer_data->keys();
  if (keys_data == nullptr) return absl::OkStatus();

  ABSL_ASSIGN_OR_RETURN(
      auto decoder,
      elias_fano::ForwardDecoder::Make(absl::MakeSpan(
          reinterpret_cast<const char*>(feature_indexer_data->keys()->data()),
          feature_indexer_data->keys()->size())));
  const std::size_t num_keys = decoder.size();
  dic.reserve(num_keys);

  while (!decoder.done()) {
    dic.emplace(decoder.value(), decoder.index());
    decoder.Next();
  }
  auto fi = FeatureIndexer::New(feature_indexer_data);
  ABSL_RETURN_IF_ERROR(fi->status());
  return fi->ExportWeights(&weight_vector);
}

}  // namespace subako_nlp
