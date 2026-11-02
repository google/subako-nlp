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

#ifndef SUBAKO_NLP_STRUCTURED_PERCEPTRON_MUTABLE_FEATURE_WEIGHTS_H_
#define SUBAKO_NLP_STRUCTURED_PERCEPTRON_MUTABLE_FEATURE_WEIGHTS_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/status/status.h"
#include "absl/status/status_builder.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "subako_nlp/structured_perceptron/feature.h"
#include "subako_nlp/structured_perceptron/feature_indexer.h"
#include "subako_nlp/structured_perceptron/feature_indexer.lite.fbs.h"
#include "subako_nlp/structured_perceptron/feature_indexer_build.h"

namespace subako_nlp {

// This feature indexer is initialized with a fixed set of
// features and allows adjusting the weights.
//
// `id` method is thread-safe.
class MutableFeatureWeights : public BaseFeatureIndexer {
 public:
  // `dic` and `weight_vector` are generally very large and should not be copied
  // by accident, so we restrict the arguments to rvalue references.
  static absl::StatusOr<std::unique_ptr<MutableFeatureWeights>> Make(
      absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType>&& dic,
      FloatFeatureWeightVector&& weight_vector,
      FeatureIndexerHashFunction hash_fn) {
    auto result = std::make_unique<MutableFeatureWeights>(
        std::move(dic), std::move(weight_vector), hash_fn);
    ABSL_RETURN_IF_ERROR(result->status());
    return result;
  }

  MutableFeatureWeights(
      absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType>&& dic,
      FloatFeatureWeightVector&& weight_vector,
      FeatureIndexerHashFunction hash_fn)
      : BaseFeatureIndexer(hash_fn),
        dic_(std::move(dic)),
        weight_vector_(std::move(weight_vector)) {
    if (dic_.size() != weight_vector_.size()) {
      status_ = absl::StatusBuilder(absl::StatusCode::kInvalidArgument)
                << "dic.size() != weight_vector.size() (" << dic_.size()
                << " != " << weight_vector_.size() << ")";
    } else {
      status_ = absl::OkStatus();
    }
  }

  ~MutableFeatureWeights() override = default;

  IndexedFloatFeature::IndexType idFromFingerprint(
      IndexedFloatFeature::IndexType fp) const final {
    const auto it = dic_.find(fp);
    return it != dic_.end() ? it->second : IndexedFloatFeature::kInvalidIndex;
  }

  std::size_t size() const final { return weight_vector_.size(); }

  absl::Status status() const final { return status_; }

  float Dot(absl::Span<const IndexedFloatFeature> fv) const final {
    return weight_vector_.data() * fv;
  }
  using BaseFeatureIndexer::Dot;

  float GetWeight(IndexedFloatFeature::IndexType index) const final {
    return weight_vector_[index];
  }

  FloatFeatureWeightVector* mutable_weight_vector() { return &weight_vector_; }

  absl::Status ExportToVectors(std::vector<uint32_t>& out_keys,
                               FloatFeatureWeightVector& out_weights) const {
    ABSL_RETURN_IF_ERROR(status());
    return FeatureIndexMapToVectors(dic_, weight_vector_, out_keys,
                                    out_weights);
  }

  // Builds `FeatureIndexerData` (for use with `FeatureIndexer`).
  //
  // If `debug_features` are given, they will be re-ordered as per the final
  // save order.
  //
  // `DebugFeature` can be any moveable type.
  template <typename DebugFeature = std::string>
  absl::StatusOr<flatbuffers::Offset<FeatureIndexerData>> Save(
      flatbuffers::FlatBufferBuilder* fbb,
      std::vector<absl::InlinedVector<DebugFeature, 1>>* debug_features_opt =
          nullptr) const {
    ABSL_RETURN_IF_ERROR(status());
    return BuildFeatureIndexerData(dic_, weight_vector_, hash_fn_, fbb,
                                   debug_features_opt);
  }

  const absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType> dic_;
  FloatFeatureWeightVector weight_vector_;

  absl::Status status_;
};

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_STRUCTURED_PERCEPTRON_MUTABLE_FEATURE_WEIGHTS_H_
