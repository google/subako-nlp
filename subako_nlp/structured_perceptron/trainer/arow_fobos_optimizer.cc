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

#include "subako_nlp/structured_perceptron/trainer/arow_fobos_optimizer.h"

#include <algorithm>
#include <memory>
#include <ostream>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "gloop/util/status/ret_check.h"
#include "subako_nlp/structured_perceptron/feature.h"
#include "subako_nlp/structured_perceptron/trainer/instance.h"

namespace subako_nlp {

std::ostream& operator<<(std::ostream& out,
                         const ArowFobosOptimizerParams& params) {
  return out << "r=" << params.r << " C=" << params.c;
}

void ArowFobosOptimizer::PrintDebugString(std::ostream& os) const {
  os << "AROW + FOBOS optimizer with " << params_;
}

ArowFobosOptimizer::~ArowFobosOptimizer() = default;

absl::StatusOr<std::unique_ptr<ArowFobosOptimizer>> ArowFobosOptimizer::Build(
    ArowFobosOptimizerParams params) {
  RET_CHECK_GT(params.r, 0.0);
  RET_CHECK_GT(params.c, 0.0);

  // Can't use make_unique with a private constructor.
  return std::unique_ptr<ArowFobosOptimizer>(new ArowFobosOptimizer(params));
}

absl::Status ArowFobosOptimizer::Optimize(
    const std::vector<std::unique_ptr<InstanceInterface>>& xs,
    const InstanceInterface::Result& result, FloatFeatureWeightVector* weights,
    float* sum_loss) {
  // margin = w * gradient.
  const float margin = *weights * result.gradient;

  // Considers margin-based loss.
  const float xi = result.loss - margin;
  if (xi <= 0.0) return absl::OkStatus();

  *sum_loss += xi;

  float confidence = 0.0;
  for (const auto [idx, val] : result.gradient) {
    covs_.MaybeExpand(idx, 1.0);
    confidence += val * val * covs_[idx];
  }

  // Training with "Adaptive Regularization of Weight Vectors", AROW.
  // https://papers.nips.cc/paper/3848-adaptive-regularization-of-weight-vectors.pdf
  const float alpha = (result.loss - margin) / (confidence + params_.r);
  RET_CHECK_GT(alpha, 0.0);

  // L1 regularization with cumulative penalty:
  // Stochastic Gradient Descent Training for
  // L1-regularized Log-linear Models with Cumulative Penalty
  // http://www.aclweb.org/anthology/P/P09/P09-1054.pdf
  u_ += params_.c / xs.size();
  for (const auto [idx, v] : result.gradient) {
    weights->MaybeExpand(idx);
    q_.MaybeExpand(idx);
    const float c = covs_[idx];
    const float wt = (*weights)[idx] + alpha * c * v;
    if (wt > 0) {
      (*weights)[idx] = std::max(0.0f, wt - (u_ + q_[idx]));
    } else {
      (*weights)[idx] = std::min(0.0f, wt + (u_ - q_[idx]));
    }

    covs_[idx] = 1.0 / ((1.0 / c) + (v * v / params_.r));
    q_[idx] += ((*weights)[idx] - wt);
  }

  return absl::OkStatus();
}

}  // namespace subako_nlp
