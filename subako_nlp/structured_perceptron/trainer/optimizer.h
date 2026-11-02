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

#ifndef SUBAKO_NLP_STRUCTURED_PERCEPTRON_TRAINER_OPTIMIZER_H_
#define SUBAKO_NLP_STRUCTURED_PERCEPTRON_TRAINER_OPTIMIZER_H_

#include <iosfwd>
#include <memory>
#include <ostream>
#include <vector>

#include "absl/status/status.h"
#include "subako_nlp/structured_perceptron/feature.h"
#include "subako_nlp/structured_perceptron/trainer/instance.h"

namespace subako_nlp {

class OptimizerInterface {
 public:
  OptimizerInterface() = default;
  virtual ~OptimizerInterface() = default;
  virtual absl::Status Optimize(
      const std::vector<std::unique_ptr<InstanceInterface>>& xs,
      const InstanceInterface::Result& result,
      FloatFeatureWeightVector* weights, float* sum_loss) = 0;
  friend std::ostream& operator<<(std::ostream& os,
                                  const OptimizerInterface& optimizer);

 protected:
  virtual void PrintDebugString(std::ostream& os) const = 0;
};

std::ostream& operator<<(std::ostream& os, const OptimizerInterface& optimizer);

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_STRUCTURED_PERCEPTRON_TRAINER_OPTIMIZER_H_
