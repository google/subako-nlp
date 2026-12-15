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

#include "subako_nlp/structured_perceptron/trainer/online_trainer.h"

#include <algorithm>
#include <memory>
#include <optional>
#include <random>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/log/log.h"
#include "absl/random/uniform_int_distribution.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/synchronization/mutex.h"
#include "gloop/base/sysinfo.h"
#include "gloop/thread/fiber/contrib/bounded_bundle/bounded_bundle.h"
#include "gloop/util/status/ret_check.h"
#include "subako_nlp/structured_perceptron/feature.h"
#include "subako_nlp/structured_perceptron/metric_aggregator.h"
#include "subako_nlp/structured_perceptron/trainer/instance.h"
#include "subako_nlp/structured_perceptron/trainer/optimizer.h"

namespace subako_nlp {

OnlineTrainer::OnlineTrainer() = default;
OnlineTrainer::~OnlineTrainer() = default;

absl::Status OnlineTrainer::Add(std::unique_ptr<InstanceInterface> instance) {
  train_instances_.push_back(std::move(instance));
  return absl::OkStatus();
}

absl::Status OnlineTrainer::AddTest(
    std::unique_ptr<InstanceInterface> instance) {
  test_instances_.push_back(std::move(instance));
  return absl::OkStatus();
}

namespace {

// We use this instead of `std::shuffle` because the output of `std::shuffle`
// is stdlib implementation-defined.
template <class It, class RandGen>
void Shuffle(const It begin, const It end, RandGen* rnd) {
  auto size = std::distance(begin, end);
  for (decltype(size) i = 1; i < size; ++i) {
    std::iter_swap(begin + i,
                   begin + absl::uniform_int_distribution<int>(0, i)(*rnd));
  }
}

}  // namespace

absl::Status OnlineTrainer::Train(
    OptimizerInterface* optimizer, FloatFeatureWeightVector* weights,
    float* absl_nullable best_accuracy,
    std::optional<std::mt19937_64::result_type> seed) const {
  return Train(optimizer, weights, best_accuracy, TrainOptions{.seed = seed});
}

absl::Status OnlineTrainer::Train(OptimizerInterface* optimizer,
                                  FloatFeatureWeightVector* weights,
                                  float* absl_nullable best_accuracy,
                                  const TrainOptions& options) const {
  RET_CHECK(!train_instances_.empty());
  RET_CHECK(weights);
  RET_CHECK_GT(options.max_epochs, 0);
  RET_CHECK_GT(options.best_tolerant_epochs, 0);

  LOG(INFO) << "Number of sentences:  " << train_instances_.size();
  LOG(INFO) << "Initial weights size: " << weights->size();
  LOG(INFO) << "Max epochs:           " << options.max_epochs;
  LOG(INFO) << "Best tolerant epochs: " << options.best_tolerant_epochs;
  LOG(INFO) << *optimizer;

  for (const std::unique_ptr<InstanceInterface>& inst : train_instances_)
    inst->Init();
  for (const std::unique_ptr<InstanceInterface>& inst : test_instances_)
    inst->Init();

  evaluation::MetricAggregator train_metric_aggregator, test_metric_aggregator;

  // Before the first optimization pass, compute baseline test accuracy.
  {
    absl::Mutex mutex;
    thread::BoundedBundle bundle(NumCPUs());
    for (const std::unique_ptr<InstanceInterface>& test_instance :
         test_instances_) {
      bundle.Add([test_instance = test_instance.get(), weights,
                  &test_metric_aggregator, &mutex]() {
        const InstanceInterface::Result result =
            test_instance->Decode(*weights);
        absl::MutexLock lock(mutex);
        test_metric_aggregator.Add(result.cmatrix);
      });
    }
    bundle.JoinAll();
  }
  LOG(INFO) << "epoch=INIT"
            << " Test(acc=" << test_metric_aggregator.accuracy()
            << " F1=" << test_metric_aggregator.fscore() << ") non_zero="
            << 1.0 * weights->non_zero_size() / weights->size();

  float max_test_accuracy = test_metric_aggregator.accuracy();
  int converge = 0;  // Epochs in a row without improvement (see below)
  int best_epoch = -1;
  FloatFeatureWeightVector best_weights = *weights;

  std::vector<int> instance_index(train_instances_.size());
  for (int i = 0; i < instance_index.size(); ++i) instance_index[i] = i;

  // We use a fixed random seed for reproducibility.
  // Models trained from the same data and with the same hyperparameters
  // will be identical.
  std::mt19937_64::result_type seed_value = options.seed.has_value()
                                                ? options.seed.value()
                                                : std::mt19937_64::default_seed;
  std::mt19937_64 rand_gen(seed_value);
  for (int epoch = 0; epoch < options.max_epochs; ++epoch) {
    float sum_loss = 0.0;
    train_metric_aggregator.Clear();
    test_metric_aggregator.Clear();
    if (options.seed.has_value()) {
      Shuffle(instance_index.begin(), instance_index.end(), &rand_gen);
    }

    // Starts one epoch.
    for (int i = 0; i < instance_index.size(); ++i) {
      const InstanceInterface::Result result =
          train_instances_[instance_index[i]]->Decode(*weights);
      RET_CHECK_GE(result.loss, 0.0);

      train_metric_aggregator.Add(result.cmatrix);

      // If the decoder's result is equal to the oracle result, do nothing.
      if (result.loss == 0.0) {
        continue;
      }

      ABSL_RETURN_IF_ERROR(
          optimizer->Optimize(train_instances_, result, weights, &sum_loss));
    }

    // Compute test set accuracy.
    {
      absl::Mutex mutex;
      thread::BoundedBundle bundle(NumCPUs());
      for (const std::unique_ptr<InstanceInterface>& test_instance :
           test_instances_) {
        bundle.Add([test_instance = test_instance.get(), weights,
                    &test_metric_aggregator, &mutex]() {
          const InstanceInterface::Result result =
              test_instance->Decode(*weights);
          absl::MutexLock lock(mutex);
          test_metric_aggregator.Add(result.cmatrix);
        });
      }
      bundle.JoinAll();
    }

    // End epoch.

    const float train_exact_acc = train_metric_aggregator.exact_accuracy();
    const float test_exact_acc = test_metric_aggregator.exact_accuracy();
    LOG(INFO).NoPrefix() << "epoch=" << epoch
                         << " avg_loss=" << sum_loss / train_instances_.size()
                         << " Train(acc=" << train_metric_aggregator.accuracy()
                         << " F1=" << train_metric_aggregator.fscore()
                         << " exact=" << train_exact_acc
                         << ") Test(acc=" << test_metric_aggregator.accuracy()
                         << " F1=" << test_metric_aggregator.fscore()
                         << " exact=" << test_exact_acc << ") non_zero="
                         << 1.0 * weights->non_zero_size() / weights->size();

    // Stop the iteration if test accuracy decreases (or doesn't increase).
    if (test_metric_aggregator.accuracy() <= max_test_accuracy) {
      ++converge;
      if (converge == options.best_tolerant_epochs) break;
    } else {
      converge = 0;
    }

    if (epoch == 0 || max_test_accuracy < test_metric_aggregator.accuracy()) {
      best_weights = *weights;
      best_epoch = epoch;
      max_test_accuracy = test_metric_aggregator.accuracy();
      LOG(INFO).NoPrefix() << "Updating best weights: Test accuracy="
                           << max_test_accuracy << " exact=" << test_exact_acc;
    }

    // If the loss reached zero, further iterations will not change the weights.
    if (sum_loss == 0) break;
  }

  if (best_epoch + 1 != options.max_epochs) *weights = std::move(best_weights);
  if (best_accuracy != nullptr) *best_accuracy = max_test_accuracy;

  return absl::OkStatus();
}

}  // namespace subako_nlp
