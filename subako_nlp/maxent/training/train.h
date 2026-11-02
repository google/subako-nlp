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

#ifndef SUBAKO_NLP_MAXENT_TRAINING_TRAIN_H_
#define SUBAKO_NLP_MAXENT_TRAINING_TRAIN_H_

#include <algorithm>
#include <cstddef>
#include <iosfwd>
#include <iostream>
#include <memory>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "absl/functional/function_ref.h"
#include "absl/log/log.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "flatbuffers/flatbuffers.h"
#include "gloop/base/scheduling/low-level-support.h"
#include "gloop/base/sysinfo.h"
#include "gloop/thread/fiber/contrib/bounded_bundle/bounded_bundle.h"
#include "gloop/util/gtl/iterator_adaptors.h"
#include "subako_nlp/maxent/maxent_example.h"
#include "subako_nlp/maxent/training/maxent_trainer.h"
#include "subako_nlp/unicode/grapheme_clusters.h"

namespace subako_nlp {

struct AggregateMaxEntTrainMetrics {
  float total_loss = 0.0f;
  float avg_resubstitution_acc = 0.0f;
  float mean_avg_resubstitution_acc = 0.0f;
  std::size_t num_nonzero_weights = 0;
  std::size_t num_examples = 0;
  absl::Duration duration;

  void OutputToStream(std::ostream& out, bool include_duration = true) const;
};

std::ostream& operator<<(std::ostream& out,
                         const AggregateMaxEntTrainMetrics& metrics);

struct MaxEntTrainAndEvaluateResult {
  AggregateMaxEntTrainMetrics train_metrics;

  flatbuffers::FlatBufferBuilder data_fbb;
  flatbuffers::FlatBufferBuilder debug_data_fbb;

  absl::string_view serialized_debug_model() const {
    return absl::string_view(
        reinterpret_cast<const char*>(debug_data_fbb.GetBufferPointer()),
        debug_data_fbb.GetSize());
  }
};

namespace maxent_internal {

void LogToStream(std::ostream& out, absl::string_view model_key,
                 const absl::StatusOr<maxent::TrainingResult>& result,
                 std::size_t model_key_width, bool include_time = true);

absl::StatusOr<MaxEntTrainAndEvaluateResult> FinishTrainMaxEntClassifier(
    absl::Time started_at,
    std::vector<std::pair<std::string, absl::StatusOr<maxent::TrainingResult>>>&
        results_with_status,
    size_t max_model_key_width, std::ostream* save_training_info_to,
    const MaxEntTrainingParams& params);
}  // namespace maxent_internal

absl::StatusOr<MaxEntTrainAndEvaluateResult> TrainMaxEntClassifier(
    const std::vector<std::pair<std::string, std::vector<MaxEntExample>>>&
        examples_per_model,
    const MaxEntTrainingParams& params,
    std::ostream* save_training_info_to = nullptr);

template <typename OriginalExample>
absl::StatusOr<MaxEntTrainAndEvaluateResult>
TrainMaxEntClassifierFromPairsWithOriginal(
    absl::Span<const std::pair<
        std::string,
        std::vector<std::pair<const OriginalExample*, const MaxEntExample*>>>>
        examples_per_model,
    const MaxEntTrainingParams& params,
    std::ostream* save_training_info_to = nullptr) {
  const std::size_t num_models = examples_per_model.size();
  absl::Mutex mutex;
  std::vector<std::pair<std::string, absl::StatusOr<maxent::TrainingResult>>>
      results_with_status(num_models);
  if (params.log_to_stderr) {
    std::cerr << "Training with params: " << params << '\n';
  }
  const auto started_at = absl::Now();

  const std::size_t max_model_key_width = absl::c_accumulate(
      examples_per_model, 0, [&](std::size_t cur_max, const auto& it) {
        return std::max(cur_max, CountGraphemeClusters(it.first).value_or(0));
      });
  {
    thread::BoundedBundle bundle(NumCPUs());
    for (std::size_t i = 0; i < num_models; ++i) {
      bundle.Add([&, i]() {
        const auto& [model_name, example_pairs] = examples_per_model[i];
        results_with_status[i] = {
            model_name, maxent::TrainMaxEntModel(
                            params, gtl::deref_second_view(example_pairs))};
        if (params.log_to_stderr) {
          absl::MutexLock lock(mutex);
          maxent_internal::LogToStream(std::cerr, model_name,
                                       results_with_status[i].second,
                                       /*model_key_width=*/max_model_key_width);
        }
      });
    }
    bundle.JoinAll();
  }

  return maxent_internal::FinishTrainMaxEntClassifier(
      started_at, results_with_status, max_model_key_width,
      save_training_info_to, params);
}

// Makes labeled examples concurrently in batches using fibers.
// Input should be RandomAccessIterable of {model name, model examples} pairs.
//
// Examples with empty `label` are ignored.
template <typename Example, typename Examples>
std::vector<std::pair<std::string, std::vector<MaxEntExample>>>
ToMaxEntExamplesPerModel(
    const Examples& input,
    absl::FunctionRef<absl::StatusOr<MaxEntExample>(const Example&)> map_fn) {
  std::vector<std::pair<std::string, std::vector<MaxEntExample>>> result(
      input.size());
  thread::BoundedBundle bundle(NumCPUs());
  for (std::size_t i = 0; i < input.size(); ++i) {
    bundle.Add([&, i]() {
      const auto& pair = input[i];
      result[i] = {pair.first, ToMaxEntExamples(pair.second, map_fn)};
    });
  }
  bundle.JoinAll();
  return result;
}

// Makes labeled examples concurrently in batches using fibers.
template <typename Example, typename Examples>
std::vector<MaxEntExample> ToMaxEntExamples(
    const Examples& examples,
    absl::FunctionRef<absl::StatusOr<MaxEntExample>(const Example&)> map_fn) {
  const int total_size = examples.size();
  std::vector<MaxEntExample> result(total_size);
  thread::BoundedBundle bundle(NumCPUs());
  for (std::size_t i = 0; i < examples.size(); ++i) {
    bundle.Add([&, i]() {
      auto status_or_example = map_fn(examples[i]);
      if (status_or_example.ok()) {
        result[i] = std::move(status_or_example).value();
      } else {
        LOG(WARNING) << status_or_example.status();
      }
    });
  }
  bundle.JoinAll();
  return result;
}

template <typename Example, typename Examples>
std::vector<absl::StatusOr<MaxEntExample>> ToMaxEntExamplesWithStatus(
    const Examples& examples,
    absl::FunctionRef<absl::StatusOr<MaxEntExample>(const Example&)> map_fn) {
  std::vector<absl::StatusOr<MaxEntExample>> result(examples.size());
  thread::BoundedBundle bundle(NumCPUs());
  for (std::size_t i = 0; i < examples.size(); ++i) {
    bundle.Add([&, i]() { result[i] = map_fn(examples[i]); });
  }
  bundle.JoinAll();
  return result;
}

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_MAXENT_TRAINING_TRAIN_H_
