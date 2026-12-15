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

#ifndef SUBAKO_NLP_STRUCTURED_PERCEPTRON_TRAINER_ONLINE_TRAINER_H_
#define SUBAKO_NLP_STRUCTURED_PERCEPTRON_TRAINER_ONLINE_TRAINER_H_

#include <cstddef>
#include <memory>
#include <optional>
#include <random>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "subako_nlp/structured_perceptron/feature.h"
#include "subako_nlp/structured_perceptron/trainer/instance.h"
#include "subako_nlp/structured_perceptron/trainer/optimizer.h"

namespace subako_nlp {

// Simple online training module based.
// We can perform any online-training including binary-classification,
// multi-class classification, reranking, and structured learning.
class OnlineTrainer {
 public:
  OnlineTrainer();
  virtual ~OnlineTrainer();

  // Adds a new instance. Ownership has moved to this instance.
  // Training is performed with the return value of `InstanceInterface::Decode`
  // method.
  absl::Status Add(std::unique_ptr<InstanceInterface> instance);

  // Adds a new test instance.
  absl::Status AddTest(std::unique_ptr<InstanceInterface> instance);

  void Reserve(std::size_t size) { train_instances_.reserve(size); }
  void ReserveTest(std::size_t size) { test_instances_.reserve(size); }

  void Resize(std::size_t size) { train_instances_.resize(size); }
  void ResizeTest(std::size_t size) { test_instances_.resize(size); }

  // Sets the training instance at `index`. Used when populating instances
  // concurrently after calling `Resize`.
  void Set(std::size_t index, std::unique_ptr<InstanceInterface>&& instance) {
    train_instances_[index] = std::move(instance);
  }
  // Sets the test instance at `index`. Used when populating instances
  // concurrently after calling `ResizeTest`.
  void SetTest(std::size_t index,
               std::unique_ptr<InstanceInterface>&& instance) {
    test_instances_[index] = std::move(instance);
  }

  // Returns the size of training data.
  int size() const { return train_instances_.size(); }

  // Returns the size of test data.
  int test_size() const { return test_instances_.size(); }

  struct TrainOptions {
    // Maximum number of epochs.
    int max_epochs = 100;

    // Maximum number of consecutive epochs without test accuracy improvement
    // before stopping early.
    int best_tolerant_epochs = 8;

    // Random seed for shuffling training instances each epoch. If nullopt,
    // instances are processed in insertion order without shuffling.
    std::optional<std::mt19937_64::result_type> seed =
        std::mt19937_64::default_seed;
  };

  // Performs training with `weights`.
  // You can pass pre-trained non-zero `weights`.
  absl::Status Train(OptimizerInterface* optimizer,
                     FloatFeatureWeightVector* weights,
                     float* absl_nullable best_accuracy,
                     const TrainOptions& options) const;

  // Convenience overload using default `TrainOptions` with a custom `seed`.
  absl::Status Train(OptimizerInterface* optimizer,
                     FloatFeatureWeightVector* weights,
                     float* absl_nullable best_accuracy = nullptr,
                     std::optional<std::mt19937_64::result_type> seed =
                         std::mt19937_64::default_seed) const;

  // Returns the training instances.
  const std::vector<std::unique_ptr<InstanceInterface>>& x() const {
    return train_instances_;
  }

  // Returns the test instances.
  const std::vector<std::unique_ptr<InstanceInterface>>& x_test() const {
    return test_instances_;
  }

 private:
  std::vector<std::unique_ptr<InstanceInterface>> train_instances_;
  std::vector<std::unique_ptr<InstanceInterface>> test_instances_;
};

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_STRUCTURED_PERCEPTRON_TRAINER_ONLINE_TRAINER_H_
