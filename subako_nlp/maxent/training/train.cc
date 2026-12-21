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

#include "subako_nlp/maxent/training/train.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <ios>
#include <iostream>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/string.h"
#include "gloop/base/sysinfo.h"
#include "gloop/strings/ostringstream.h"
#include "gloop/thread/fiber/contrib/bounded_bundle/bounded_bundle.h"
#include "gloop/util/gtl/comparator.h"
#include "marisa/iostream.h"
#include "marisa/keyset.h"
#include "marisa/trie.h"
#include "subako_nlp/maxent/maxent_classifier_data.lite.fbs.h"
#include "subako_nlp/maxent/maxent_classifier_debug_data.h"
#include "subako_nlp/maxent/maxent_classifier_debug_data.lite.fbs.h"
#include "subako_nlp/maxent/maxent_example.h"
#include "subako_nlp/maxent/training/class_vocabulary.h"
#include "subako_nlp/maxent/training/maxent_trainer.h"
#include "subako_nlp/structured_perceptron/feature_indexer_build.h"
#include "subako_nlp/unicode/grapheme_clusters.h"

namespace subako_nlp {

namespace {

using ModelExamples = std::pair<std::string, std::vector<MaxEntExample>>;

AggregateMaxEntTrainMetrics ComputeTrainMetrics(
    absl::Span<
        const std::pair<std::string, absl::StatusOr<maxent::TrainingResult>>>
        results) {
  AggregateMaxEntTrainMetrics train_metrics;
  std::size_t total_resubstitution_eval_correct = 0;
  std::size_t total_resubstitution_eval_wrong = 0;
  std::size_t num_ok = 0;
  for (const auto& model_result : results) {
    if (!model_result.second.ok()) continue;
    ++num_ok;
    const auto& r = model_result.second.value();
    train_metrics.total_loss += r.total_loss;
    train_metrics.num_nonzero_weights += r.num_nonzero_weights();
    train_metrics.num_examples += r.num_examples;
    train_metrics.mean_avg_resubstitution_acc +=
        r.resubstitution_eval.accuracy();
    total_resubstitution_eval_correct += r.resubstitution_eval.correct;
    total_resubstitution_eval_wrong += r.resubstitution_eval.wrong;
  }
  train_metrics.mean_avg_resubstitution_acc /= num_ok;
  train_metrics.avg_resubstitution_acc =
      static_cast<float>(total_resubstitution_eval_correct) /
      (total_resubstitution_eval_wrong + total_resubstitution_eval_correct);
  return train_metrics;
}

}  // namespace

void AggregateMaxEntTrainMetrics::OutputToStream(std::ostream& out,
                                                 bool include_duration) const {
  out << "resubstitution accuracy: avg=" << std::fixed << std::showpoint
      << std::setprecision(4) << this->avg_resubstitution_acc
      << " μavg=" << std::fixed << std::showpoint << std::setprecision(4)
      << this->mean_avg_resubstitution_acc << "  total_loss: " << std::fixed
      << std::showpoint << std::setprecision(1) << this->total_loss
      << "  weights≠0: " << this->num_nonzero_weights
      << "  training examples: " << this->num_examples;
  if (include_duration) out << "  time: " << this->duration;
}

std::ostream& operator<<(std::ostream& out,
                         const AggregateMaxEntTrainMetrics& metrics) {
  metrics.OutputToStream(out);
  return out;
}

namespace maxent_internal {

void LogToStream(std::ostream& out, absl::string_view model_key,
                 const absl::StatusOr<maxent::TrainingResult>& result,
                 std::size_t model_key_width, bool include_time) {
  const size_t num_graphemes = CountGraphemeClusters(model_key).value_or(0);
  out << std::setw(1 + model_key_width + model_key.length() - num_graphemes)
      << model_key;
  if (!result.ok()) {
    out << "  " << result.status().message() << '\n';
    return;
  }
  const auto& r = result.value();
  out << "  acc: " << std::fixed << std::showpoint << std::setprecision(3)
      << std::setw(5) << r.resubstitution_eval.accuracy();
  out << "  loss: " << std::fixed << std::showpoint << std::setprecision(1)
      << std::setw(5) << r.total_loss;
  out << "  w≠0: " << std::fixed << std::showpoint << std::setprecision(1)
      << std::setw(6) << (r.nonzero_weights_ratio() * 100) << "% ("
      << std::setw(5) << r.num_nonzero_weights() << ")";
  out << "  exmpls: " << std::setw(6) << r.num_examples;
  out << "  steps: " << std::setw(5) << r.num_epochs;
  if (include_time) out << "  time: " << std::setw(5) << r.duration;
  out << '\n';
}

absl::StatusOr<MaxEntTrainAndEvaluateResult> FinishTrainMaxEntClassifier(
    absl::Time started_at,
    std::vector<std::pair<std::string, absl::StatusOr<maxent::TrainingResult>>>&
        results_with_status,
    size_t max_model_key_width, std::ostream* save_training_info_to,
    const MaxEntTrainingParams& params) {
  MaxEntTrainAndEvaluateResult result;
  MaxEntClassifierDebugDataEncoder debug_encoder;
  auto& fbb = result.data_fbb;

  marisa::Trie keys_trie;
  marisa::Keyset keyset;
  absl::c_sort(results_with_status, gtl::OrderByFirst{});
  for (const auto& [model_name, res] : results_with_status) {
    if (!res.ok()) continue;
    keyset.push_back(model_name);
    debug_encoder.AddDebugFeatures(std::move(res.value().debug_features));
  }
  keys_trie.build(keyset);
  const std::size_t num_ok_models = keyset.size();
  const auto model_index = [&keyset](std::uint32_t index) -> std::uint32_t {
    return keyset[index].id();
  };

  std::string trie_data;
  strings::OStringStream out{&trie_data};
  marisa::write(out, keys_trie);

  // Marisa data requires 8-byte alignment.
  fbb.ForceVectorAlignment(trie_data.size(), sizeof(std::uint8_t), 8);
  const auto fb_keys =
      fbb.CreateVector(reinterpret_cast<const std::uint8_t*>(trie_data.data()),
                       trie_data.size());

  std::vector<flatbuffers::Offset<MaxEntClassifierModelData>> models;
  models.reserve(keyset.size());
  for (const auto& [_, res_or] : results_with_status) {
    if (!res_or.ok()) continue;
    const auto& res = res_or.value();

    const std::uint32_t num_classes = res.class_vocab.num_classes();
    std::vector<flatbuffers::Offset<flatbuffers::String>> classes;
    classes.reserve(num_classes);
    for (std::uint32_t i = 0; i < num_classes; ++i) {
      const absl::string_view str = res.class_vocab.get(i);
      classes.push_back(fbb.CreateSharedString(str.data(), str.size()));
    }

    const auto fb_classes = fbb.CreateVector(classes);
    const auto fb_features =
        CopyFeatureIndexerData(res.features_and_weights(), &fbb);
    models.push_back(
        CreateMaxEntClassifierModelData(fbb, fb_classes, fb_features));
  }
  std::vector<flatbuffers::Offset<MaxEntClassifierModelData>> ordered_models(
      models.size());
  for (std::size_t i = 0; i < models.size(); ++i) {
    const auto id = model_index(i);
    ordered_models[id] = models[i];
  }
  debug_encoder.SetModelOrder(model_index);

  FinishMaxEntClassifierDataBuffer(
      fbb, CreateMaxEntClassifierData(fbb, fb_keys,
                                      fbb.CreateVector(ordered_models)));

  debug_encoder.SetMaxEntClassifierDataBuffer(&fbb);
  ABSL_ASSIGN_OR_RETURN(const auto debug_data_offset,
                        std::move(debug_encoder).Build(result.debug_data_fbb));
  FinishMaxEntClassifierModelAndDebugDataBuffer(result.debug_data_fbb,
                                                debug_data_offset);

  result.train_metrics = ComputeTrainMetrics(results_with_status);

  if (save_training_info_to != nullptr) {
    (*save_training_info_to) << "num_models: " << num_ok_models << "  ";

    result.train_metrics.OutputToStream(*save_training_info_to,
                                        /*include_duration=*/false);
    (*save_training_info_to) << "\nparams: " << params << "\n\n";
    for (const auto& result : results_with_status) {
      maxent_internal::LogToStream(*save_training_info_to, result.first,
                                   result.second,
                                   /*model_key_width=*/max_model_key_width,
                                   /*include_time=*/false);
    }
  }

  result.train_metrics.duration = absl::Now() - started_at;
  if (params.log_to_stderr) {
    std::cerr << "Training complete (" << num_ok_models
              << " models): " << result.train_metrics << '\n';
  }
  return result;
}

}  // namespace maxent_internal

absl::StatusOr<MaxEntTrainAndEvaluateResult> TrainMaxEntClassifier(
    const std::vector<ModelExamples>& examples_per_model,
    const MaxEntTrainingParams& params, std::ostream* save_training_info_to) {
  const std::size_t num_models = examples_per_model.size();
  absl::Mutex mutex;
  std::vector<std::pair<std::string, absl::StatusOr<maxent::TrainingResult>>>
      results_with_status(num_models);
  if (params.log_to_stderr) {
    std::cerr << "Training with params: " << params << '\n';
  }
  const auto started_at = absl::Now();

  const std::size_t max_model_key_width = absl::c_accumulate(
      examples_per_model, 0, [&](std::size_t cur_max, const ModelExamples& it) {
        return std::max(cur_max, CountGraphemeClusters(it.first).value_or(0));
      });
  {
    thread::BoundedBundle bundle(NumCPUs());
    for (std::size_t i = 0; i < num_models; ++i) {
      bundle.Add([&, i]() {
        const auto& input = examples_per_model[i];
        const auto& model_name = input.first;
        const auto& examples = input.second;
        results_with_status[i] = {model_name,
                                  maxent::TrainMaxEntModel(params, examples)};

        absl::MutexLock lock(mutex);
        auto& status_or_result = results_with_status[i].second;
        if (params.log_to_stderr) {
          maxent_internal::LogToStream(std::cerr, model_name, status_or_result,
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

}  // namespace subako_nlp
