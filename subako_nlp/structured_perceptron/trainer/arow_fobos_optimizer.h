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

#ifndef SUBAKO_NLP_STRUCTURED_PERCEPTRON_TRAINER_AROW_FOBOS_OPTIMIZER_H_
#define SUBAKO_NLP_STRUCTURED_PERCEPTRON_TRAINER_AROW_FOBOS_OPTIMIZER_H_

#include <iosfwd>
#include <memory>
#include <ostream>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "subako_nlp/structured_perceptron/feature.h"
#include "subako_nlp/structured_perceptron/trainer/instance.h"
#include "subako_nlp/structured_perceptron/trainer/optimizer.h"

// Implements the combined algorithm from following papers:
//
// Training with "Adaptive Regularization of Weight Vectors", AROW.
// https://papers.nips.cc/paper/3848-adaptive-regularization-of-weight-vectors.pdf
//
// L1 regularization with cumulative penalty: Stochastic Gradient Descent
// Training for L1-regularized Log-linear Models with Cumulative Penalty
// http://www.aclweb.org/anthology/P/P09/P09-1054.pdf

namespace subako_nlp {

struct ArowFobosOptimizerParams {
  float r;  // AROW
  float c;  // FOBOS
};

std::ostream& operator<<(std::ostream& out,
                         const ArowFobosOptimizerParams& params);

class ArowFobosOptimizer : public OptimizerInterface {
 public:
  ~ArowFobosOptimizer() override;

  static absl::StatusOr<std::unique_ptr<ArowFobosOptimizer>> Build(
      ArowFobosOptimizerParams params);

  absl::Status Optimize(
      const std::vector<std::unique_ptr<InstanceInterface>>& xs,
      const InstanceInterface::Result& result,
      FloatFeatureWeightVector* weights, float* sum_loss) override;

 protected:
  void PrintDebugString(std::ostream& os) const override;

 private:
  explicit ArowFobosOptimizer(ArowFobosOptimizerParams params)
      : params_(params) {}

  ArowFobosOptimizerParams params_;
  FloatFeatureWeightVector q_, covs_;
  float u_ = 0.0f;
};

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_STRUCTURED_PERCEPTRON_TRAINER_AROW_FOBOS_OPTIMIZER_H_
