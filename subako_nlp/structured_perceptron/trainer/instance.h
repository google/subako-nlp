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

#ifndef SUBAKO_NLP_STRUCTURED_PERCEPTRON_TRAINER_INSTANCE_H_
#define SUBAKO_NLP_STRUCTURED_PERCEPTRON_TRAINER_INSTANCE_H_

#include "absl/container/flat_hash_map.h"
#include "subako_nlp/structured_perceptron/evaluation.pb.h"
#include "subako_nlp/structured_perceptron/feature.h"

namespace subako_nlp {

// Base class of Instance.
class InstanceInterface {
 public:
  InstanceInterface() = default;
  virtual ~InstanceInterface() = default;

  // Called at the beginning of training.
  virtual void Init() {}

  struct Result {
    // Loss of the decoded result.
    // The loss must be >= 0.0.
    float loss = 0.0f;

    // Gradient vector of this result.
    IndexedFloatFeatureVector gradient;

    // Per-instance metric.
    evaluation::ConfusionMatrix cmatrix;

    // Clears result.
    void Clear() {
      cmatrix.Clear();
      gradient.clear();
      loss = 0.0f;
    }
  };

  // Decodes the current instance with `weight_vector` and
  // returns InstanceInterface::Result.
  virtual Result Decode(const FloatFeatureWeightVector& weight_vector) = 0;
};

// Converts a map of feature vector diffs to a sparse gradient vector of
// individual features.
//
// The result, `grad`, is a sparse vector equal to ∑_{(v, d) ∈ diff}{dv}.
void FeatureVectorDiffsToSparseGradient(
    const absl::flat_hash_map<const IndexedFloatFeatureVector*, int>& diff,
    IndexedFloatFeatureVector* grad);

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_STRUCTURED_PERCEPTRON_TRAINER_INSTANCE_H_
