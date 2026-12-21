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

#ifndef SUBAKO_NLP_STRUCTURED_PERCEPTRON_MUTABLE_FEATURE_INDEXER_H_
#define SUBAKO_NLP_STRUCTURED_PERCEPTRON_MUTABLE_FEATURE_INDEXER_H_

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
#include "gloop/util/status/ret_check.h"
#include "subako_nlp/structured_perceptron/feature.h"
#include "subako_nlp/structured_perceptron/feature_indexer.h"
#include "subako_nlp/structured_perceptron/feature_indexer.lite.fbs.h"
#include "subako_nlp/structured_perceptron/feature_indexer_build.h"

namespace subako_nlp {

// Mutable feature indexer (used during training).
class MutableFeatureIndexer : public BaseFeatureIndexer {
 public:
  static absl::StatusOr<std::unique_ptr<MutableFeatureIndexer>> Make(
      absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType> dic,
      FloatFeatureWeightVector weight_vector,
      FeatureIndexerHashFunction hash_fn) {
    auto result = std::make_unique<MutableFeatureIndexer>(
        std::move(dic), std::move(weight_vector), hash_fn);
    ABSL_RETURN_IF_ERROR(result->status());
    return result;
  }

  explicit MutableFeatureIndexer(FeatureIndexerHashFunction hash_fn)
      : BaseFeatureIndexer(hash_fn), status_(absl::OkStatus()) {}

  explicit MutableFeatureIndexer(const FeatureIndexerData* feature_indexer_data)
      : BaseFeatureIndexer(feature_indexer_data != nullptr
                               ? feature_indexer_data->hash_fn()
                               : FeatureIndexerHashFunction::FARMHASH32),
        status_(Load(feature_indexer_data)) {}

  MutableFeatureIndexer(
      absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType> dic,
      FloatFeatureWeightVector weight_vector,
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

  IndexedFloatFeature::IndexType idFromFingerprint(
      IndexedFloatFeature::IndexType fp) const final {
    if (const auto it = dic_.find(fp); it != dic_.end()) return it->second;
    const auto id =
        static_cast<IndexedFloatFeature::IndexType>(weight_vector_.size());
    dic_.emplace(fp, id);
    weight_vector_.resize(id + 1);
    return id;
  }

  std::size_t size() const final { return weight_vector_.size(); }

  // Returns the dot product with `fv`.
  float Dot(absl::Span<const IndexedFloatFeature> fv) const final {
    return weight_vector_.data() * fv;
  }
  using BaseFeatureIndexer::Dot;

  // Returns the weight of a known individual feature
  // for debugging and testing purposes.
  float GetWeight(IndexedFloatFeature::IndexType index) const final {
    return weight_vector_[index];
  }

  // Returns mutable weight vector.
  FloatFeatureWeightVector* mutable_weight_vector() const {
    return &weight_vector_;
  }

  // Builds `FeatureIndexerData` (for use with `FeatureIndexer`).
  //
  // If `debug_features` are given, they will be re-ordered as per the final
  // save order.
  //
  // `DebugFeature` can be any moveable type.
  template <typename DebugFeature = std::string>
  absl::StatusOr<flatbuffers::Offset<FeatureIndexerData>> Save(
      flatbuffers::FlatBufferBuilder& fbb,
      std::vector<absl::InlinedVector<DebugFeature, 1>>* debug_features_opt =
          nullptr) const {
    ABSL_RETURN_IF_ERROR(status());
    return BuildFeatureIndexerData(dic_, weight_vector_, hash_fn_, fbb,
                                   debug_features_opt);
  }

  // TODO: Remove once callers migrate to FlatBufferBuilder&.
  template <typename DebugFeature = std::string>
  absl::StatusOr<flatbuffers::Offset<FeatureIndexerData>> Save(
      flatbuffers::FlatBufferBuilder* fbb,
      std::vector<absl::InlinedVector<DebugFeature, 1>>* debug_features_opt =
          nullptr) const {
    RET_CHECK_NE(fbb, nullptr);
    return Save<DebugFeature>(*fbb, debug_features_opt);
  }

  // Adds or a sets a weight for the given key.
  // Saves debug feature information.
  template <typename DebugFeature>
  void AppendWeight(
      std::string key, float weight,
      std::vector<absl::InlinedVector<DebugFeature, 1>>& debug_features,
      DebugFeature&& debug_feature) const {
    const std::size_t idx = id(key);
    weight_vector_[idx] = weight;
    if (debug_features.size() == idx) {
      debug_features.push_back({std::forward<DebugFeature>(debug_feature)});
    } else {
      // hash conflict
      debug_features[idx].push_back(std::forward<DebugFeature>(debug_feature));
    }
  }

  absl::Status status() const final { return status_; }

 private:
  absl::Status Load(const FeatureIndexerData* feature_indexer_data);

  // Mapping between feature hashes and weight vector indices.
  mutable absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType>
      dic_;

  mutable FloatFeatureWeightVector weight_vector_;

  absl::Status status_;

  friend class ConcurrentFeatureCollector;
};

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_STRUCTURED_PERCEPTRON_MUTABLE_FEATURE_INDEXER_H_
