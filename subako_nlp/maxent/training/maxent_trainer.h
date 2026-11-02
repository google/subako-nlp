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

#ifndef SUBAKO_NLP_MAXENT_TRAINING_MAXENT_TRAINER_H_
#define SUBAKO_NLP_MAXENT_TRAINING_MAXENT_TRAINER_H_

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <iterator>
#include <memory>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "flatbuffers/flatbuffers.h"
#include "subako_nlp/maxent/maxent_classifier.h"
#include "subako_nlp/maxent/maxent_classifier_debug_data.h"
#include "subako_nlp/maxent/maxent_example.h"
#include "subako_nlp/maxent/maxent_feature.h"
#include "subako_nlp/maxent/training/class_vocabulary.h"
#include "subako_nlp/structured_perceptron/feature.h"
#include "subako_nlp/structured_perceptron/feature_indexer.h"
#include "subako_nlp/structured_perceptron/feature_indexer.lite.fbs.h"
#include "subako_nlp/structured_perceptron/mutable_feature_indexer.h"

namespace subako_nlp {

struct MaxEntTrainingParams {
  float learning_rate = 18.0f;              // α
  float beta = 1.0f;                        // β
  float l1_regularization_strength = 2.0f;  // λ₁
  float l2_regularization_strength = 0.0f;  // λ₂
  float stop_at_loss_delta = 5e-6f;
  float stop_at_loss_ratio = 0.99999f;

  // Return an error status if the resulting model is guaranteed to always
  // predict the same class.
  bool fail_if_always_predicts_same_class = true;

  // Whether to output model training stats to stderr.
  bool log_to_stderr = true;

  // If non-zero, log training stats every N epochs.
  uint32_t log_every_n_epochs = 0;

  // An optional mechanism to enforce a particular ordering of label weights in
  // the outputs. Particularly useful for binary classifiers in which only one
  // set of weights is stored. To ensure the positive label (or whatever is most
  // intuitive) is used, set class_order = {'my_positive_label'}.
  //
  // Any classes not specified here will be stored in the order they're
  // encountered in the training data.
  std::vector<std::string> class_order;
};

std::ostream& operator<<(std::ostream& out, const MaxEntTrainingParams& params);

namespace maxent {

struct ClassEvaluationResultMisprediction {
  std::size_t example_index;
  std::size_t predicted_class;
};

struct ClassEvaluationResult {
  std::size_t correct = 0;
  std::size_t wrong = 0;
  std::vector<ClassEvaluationResultMisprediction> wrong_predictions;
};

struct ModelEvaluationResult {
  std::size_t correct = 0;
  std::size_t wrong = 0;
  float accuracy() const {
    return static_cast<float>(correct) / (correct + wrong);
  }
  std::vector<ClassEvaluationResult> per_class;
};

struct TrainingResult {
  // Backing storage for `features_and_weights`.
  flatbuffers::FlatBufferBuilder fbb;

  std::vector<absl::InlinedVector<MaxEntFeatureAndClassIndex, 1>>
      debug_features;

  ClassVocabulary class_vocab;

  std::size_t num_epochs = 0;
  std::size_t num_examples = 0;
  float total_loss = 0.0f;
  std::size_t num_weights = 0;  // includes zero weights
  absl::Duration duration;

  ModelEvaluationResult resubstitution_eval;

  const FeatureIndexerData& features_and_weights() const {
    return *flatbuffers::GetRoot<FeatureIndexerData>(fbb.GetBufferPointer());
  }

  std::size_t num_nonzero_weights() const {
    return features_and_weights()
        .weights_as_FeatureWeightsFloats()
        ->weights()
        ->size();
  }

  float nonzero_weights_ratio() const {
    return static_cast<float>(num_nonzero_weights()) / num_weights;
  }

  std::size_t num_classes() const { return class_vocab.num_classes(); }
};

namespace maxent_internal {

// A MaxEnt example with feature hashes.
struct MaxEntHashedExample {
  // Categorical class ID (oracle).
  std::uint32_t class_index;

  // Hashed features per class.
  std::vector<std::vector<IndexedFloatFeature::IndexType>> features_per_class;
};

template <typename Container>
std::vector<MaxEntHashedExample> HashExamples(
    Container&& maxent_examples, const ClassVocabulary& class_vocab,
    const absl::flat_hash_set<MaxEntFeature, MaxEntFeatureHasher>& skip_set,
    MutableFeatureIndexer& feature_indexer,
    std::vector<absl::InlinedVector<MaxEntFeatureAndClassIndex, 1>>&
        debug_features) {
  // In binary classification we train a single classifier for the first class.
  const std::size_t num_classes = class_vocab.num_classes();
  const std::size_t num_classes_to_train = num_classes == 2 ? 1 : num_classes;

  // Seen features per class. Used to distinguish identical features from
  // hash conflicts when building the debug features.
  std::vector<absl::flat_hash_set<MaxEntFeature, MaxEntFeatureHasher>>
      seen_features_per_class(num_classes_to_train);

  // Buffer for building feature strings.
  std::string string_buf;

  std::vector<MaxEntHashedExample> result;
  const auto hash_example_for_class = [&, num_classes](
                                          const MaxEntExample& example,
                                          std::uint32_t class_index) {
    std::vector<IndexedFloatFeature::IndexType> features;
    auto& seen_features = seen_features_per_class[class_index];
    const auto add_debug_feature = [&](const MaxEntFeature& feature) {
      if (seen_features.contains(feature)) return;
      seen_features.insert(feature);
      feature_indexer.AppendWeight(
          string_buf, 0.0f, debug_features,
          MaxEntFeatureAndClassIndex{OwnedMaxEntFeature(feature), class_index});
    };

    MaxEntClassifierBiasFeatureKey(class_index, num_classes, &string_buf);
    features.push_back(feature_indexer.id(string_buf));
    add_debug_feature(MaxEntFeature{});

    for (const auto& owned_feature : example.features) {
      const auto feature = owned_feature.AsMaxEntFeature();
      if (skip_set.contains(feature)) continue;
      MaxEntClassifierFeatureKey(feature, class_index, num_classes,
                                 &string_buf);
      features.push_back(feature_indexer.id(string_buf));
      add_debug_feature(feature);
    }
    return features;
  };

  result.reserve(maxent_examples.size());
  for (const auto& maxent_example : maxent_examples) {
    if (maxent_example.label.empty()) continue;
    const std::int32_t oracle_class_index =
        class_vocab.get(maxent_example.label);
    DCHECK(oracle_class_index != -1) << maxent_example.label;
    MaxEntHashedExample example{
        .class_index = static_cast<std::uint32_t>(oracle_class_index)};
    example.features_per_class.reserve(num_classes_to_train);
    for (std::int32_t class_index = 0; class_index < num_classes_to_train;
         ++class_index) {
      example.features_per_class.push_back(
          hash_example_for_class(maxent_example, class_index));
    }
    result.push_back(std::move(example));
  }
  return result;
}

struct TrainLoopResult {
  std::size_t num_epochs;
  float loss;
};

TrainLoopResult TrainLoop(const MaxEntTrainingParams& params,
                          absl::Span<const MaxEntHashedExample> examples,
                          std::size_t num_classes,
                          FloatFeatureWeightVector& weights);

// Returns features that appear in all the given examples.
template <typename Container>
absl::flat_hash_set<MaxEntFeature, MaxEntFeatureHasher> GetFeaturesToSkip(
    Container&& examples) {
  absl::flat_hash_map<MaxEntFeature, size_t, MaxEntFeatureHasher>
      feature_to_count;
  size_t num_valid_examples = examples.size();
  for (const MaxEntExample& example : examples) {
    if (example.label.empty()) {
      --num_valid_examples;
      continue;
    }
    for (const OwnedMaxEntFeature& feature : example.features) {
      ++feature_to_count[AsMaxEntFeature(feature)];
    }
  }
  absl::flat_hash_set<MaxEntFeature, MaxEntFeatureHasher> result;
  for (const auto& [feature, count] : feature_to_count) {
    if (count == num_valid_examples) result.insert(feature);
  }
  return result;
}

bool AlwaysPredictsTheSameClass(const TrainingResult& result);

}  // namespace maxent_internal

// Examples with empty `label` are ignored.
template <typename Container>
ModelEvaluationResult EvaluateMaxEntModel(const TrainingResult& training_result,
                                          Container&& maxent_examples) {
  ModelEvaluationResult result;
  const std::size_t num_classes = training_result.num_classes();
  result.per_class.resize(num_classes);
  std::vector<float> predictions;
  predictions.reserve(num_classes);

  const auto fi = FeatureIndexer::New(&training_result.features_and_weights());
  IndexedFloatFeatureVector fv;
  std::string string_buf;

  const std::size_t num_classes_to_predict = num_classes == 2 ? 1 : num_classes;
  size_t i = 0;
  for (const MaxEntExample& example : maxent_examples) {
    if (example.label.empty()) continue;
    predictions.clear();
    for (std::uint32_t class_index = 0; class_index < num_classes_to_predict;
         ++class_index) {
      MaxEntClassifier::ToFeatureVector(example.features, *fi, class_index,
                                        num_classes, &string_buf, &fv);
      predictions.push_back(fi->Dot(fv));
    }
    if (num_classes == 2) predictions.push_back(0.0f);

    const std::uint32_t predicted =
        std::distance(predictions.begin(), absl::c_max_element(predictions));
    const std::uint32_t oracle = training_result.class_vocab.get(example.label);

    ClassEvaluationResult& per_class_result = result.per_class[oracle];
    if (predicted == oracle) {
      ++result.correct;
      ++per_class_result.correct;
    } else {
      ++result.wrong;
      ++per_class_result.wrong;
      per_class_result.wrong_predictions.push_back({i, predicted});
    }
    ++i;
  }
  return result;
}

// FTRL proximal training.
// Examples with empty `label` are ignored.
template <typename Container>
absl::StatusOr<TrainingResult> TrainMaxEntModel(
    const MaxEntTrainingParams& params, Container&& maxent_examples) {
  const auto started_at = absl::Now();
  TrainingResult result{.fbb{},
                        .class_vocab = maxent::BuildClassVocabulary(
                            maxent_examples, params.class_order)};
  maxent::ClassVocabulary& class_vocab = result.class_vocab;
  MutableFeatureIndexer mutable_fi{FeatureIndexerHashFunction::FARMHASH32};
  const auto hashed_examples = maxent_internal::HashExamples(
      maxent_examples, class_vocab,
      maxent_internal::GetFeaturesToSkip(maxent_examples), mutable_fi,
      result.debug_features);
  result.num_examples = hashed_examples.size();
  result.num_weights = mutable_fi.size();

  if (class_vocab.num_classes() == 0) {
    return absl::InternalError("Model has 0 classes");
  }
  const auto [num_epochs, total_loss] = maxent_internal::TrainLoop(
      params, hashed_examples, class_vocab.num_classes(),
      *mutable_fi.mutable_weight_vector());
  result.num_epochs = num_epochs;
  result.total_loss = total_loss;

  ABSL_ASSIGN_OR_RETURN(flatbuffers::Offset<FeatureIndexerData> fi_offset,
                        mutable_fi.Save(&result.fbb, &result.debug_features));
  result.fbb.Finish(fi_offset);

  result.resubstitution_eval = EvaluateMaxEntModel(result, maxent_examples);
  result.duration = absl::Now() - started_at;

  if (params.fail_if_always_predicts_same_class &&
      maxent_internal::AlwaysPredictsTheSameClass(result)) {
    return absl::InternalError("always predicts the same class, skipping");
  }

  return result;
}

}  // namespace maxent
}  // namespace subako_nlp

#endif  // SUBAKO_NLP_MAXENT_TRAINING_MAXENT_TRAINER_H_
