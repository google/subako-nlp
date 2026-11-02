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

#ifndef SUBAKO_NLP_MAXENT_MAXENT_CLASSIFIER_DEBUG_DATA_H_
#define SUBAKO_NLP_MAXENT_MAXENT_CLASSIFIER_DEBUG_DATA_H_

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/inlined_vector.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "flatbuffers/vector.h"
#include "subako_nlp/maxent/maxent_classifier_data.lite.fbs.h"
#include "subako_nlp/maxent/maxent_classifier_debug_data.lite.fbs.h"
#include "subako_nlp/maxent/maxent_feature.h"

namespace subako_nlp {

struct MaxEntFeatureAndClassIndex {
  OwnedMaxEntFeature feature;
  std::uint32_t class_index;
};

// Decodes the entire Subako NLP MaxEnt classifier debug data.
//
// Outer vector: 1 element per model (trie key index).
// Middle vector: 1 element per feature hash (hash ID index).
// Inner vector: 1 element per feature corresponding to that hash (unordered).
//
// This could be much nicer and without allocations with C++20 generators.
absl::StatusOr<std::vector<
    std::vector<absl::InlinedVector<MaxEntFeatureAndClassIndex, 1>>>>
DecodeMaxEntClassifierDebugData(const MaxEntClassifierModelAndDebugData* data);

// Encodes Subako NLP MaxEnt classifier debug data.
class MaxEntClassifierDebugDataEncoder {
 public:
  // Adds all debug features for a model.
  // Element index must correspond to the feature hash index.
  void AddDebugFeatures(
      std::vector<absl::InlinedVector<MaxEntFeatureAndClassIndex, 1>>
          debug_features) {
    model_debug_features_.push_back(std::move(debug_features));
  }

  // Reorders the models according to the given order.
  void SetModelOrder(absl::FunctionRef<std::uint32_t(std::uint32_t)> index) {
    decltype(model_debug_features_) ordered(model_debug_features_.size());
    for (std::uint32_t i = 0; i < model_debug_features_.size(); ++i)
      ordered[index(i)] = std::move(model_debug_features_[i]);
    model_debug_features_ = std::move(ordered);
  }

  // Sets the MaxEnt classifier FlatBuffer builder.
  // The builder must be finished with the root `MaxEntClassifierData`.
  void SetMaxEntClassifierDataBuffer(
      const flatbuffers::FlatBufferBuilder* fbb) {
    classifier_fbb_ = fbb;
    models_ = GetMaxEntClassifierData(fbb->GetBufferPointer())->models();
  }

  // Builds the `MaxEntClassifierModelAndDebugData` buffer.
  // Does not finish the buffer.
  absl::StatusOr<flatbuffers::Offset<MaxEntClassifierModelAndDebugData>> Build(
      flatbuffers::FlatBufferBuilder& model_with_debug_fbb) &&;

 private:
  std::pair<std::vector<std::string>, std::vector<std::string>>
  GetUniqueFeatureValuesAndTypes();

  const flatbuffers::FlatBufferBuilder* classifier_fbb_;
  const flatbuffers::Vector<flatbuffers::Offset<MaxEntClassifierModelData>>*
      models_;
  std::vector<std::uint32_t> num_classes_;
  std::vector<std::vector<absl::InlinedVector<MaxEntFeatureAndClassIndex, 1>>>
      model_debug_features_;
};

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_MAXENT_MAXENT_CLASSIFIER_DEBUG_DATA_H_
