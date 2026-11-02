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

#ifndef SUBAKO_NLP_MAXENT_MAXENT_CLASSIFIER_H_
#define SUBAKO_NLP_MAXENT_MAXENT_CLASSIFIER_H_

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/optional.h"
#include "absl/types/span.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffers.h"
#include "flatbuffers/vector.h"
#include "marisa/agent.h"
#include "marisa/trie.h"
#include "subako_nlp/maxent/maxent_classifier_data.lite.fbs.h"
#include "subako_nlp/maxent/maxent_feature.h"
#include "subako_nlp/structured_perceptron/feature.h"
#include "subako_nlp/structured_perceptron/feature_indexer.h"

namespace subako_nlp {

// Diagnostic information for a single class.
struct MaxEntClassDiagnostic {
  MaxEntClassDiagnostic(
      std::string classname, float score, float bias,
      std::vector<std::pair<MaxEntFeature, std::optional<float>>>&& features)
      : classname(std::move(classname)),
        score(score),
        bias(bias),
        features(features) {}

  std::string classname;

  float score;
  float bias;

  std::vector<std::pair<MaxEntFeature, std::optional<float>>> features;
};

// Formats a class diagnostic into a single line, containing only the features
// with weights.
struct MaxEntClassDiagnosticShortFormatter {
  void operator()(std::string* out,
                  const MaxEntClassDiagnostic& diagnostic) const;
};

// Formats a class diagnostic into a table.
struct MaxEntClassDiagnosticLongFormatter {
  void operator()(std::string* out,
                  const MaxEntClassDiagnostic& diagnostic) const;
};

class MaxEntClassifier {
 public:
  // A hypothesis is a pair of a class and a float representing
  // its (unnormalized) negative log-likelihood.
  using Hypothesis = std::pair<absl::string_view, float>;

  static absl::StatusOr<MaxEntClassifier> Create(
      const MaxEntClassifierData* data);

  MaxEntClassifier(MaxEntClassifier&&) noexcept = default;
  MaxEntClassifier& operator=(MaxEntClassifier&&) noexcept = default;
  ~MaxEntClassifier() = default;

  // Returns the most likely class.
  // Returns an empty string if the given `model_key` is not found.
  absl::string_view Classify(absl::string_view model_key,
                             absl::Span<const MaxEntFeature> features) const;

  // Populates a vector with hypotheses in order of decreasing likelihood,
  // returning false if the model_key is not found, or if no disambiguating
  // features are found. In the case of ties, ordering is
  // implementation-defined.
  bool Classify(absl::string_view model_key,
                absl::Span<const MaxEntFeature> features,
                std::vector<Hypothesis>* hypotheses) const;

  // Get information to debug this classification, e.g. each feature's
  // contribution to the result.
  // Returns a brief summary of feature weights with one line per class.
  std::string GetDiagnostics(absl::string_view model_key,
                             absl::Span<const MaxEntFeature> features) const;

  // Get information to debug this classification, e.g. each feature's
  // contribution to the result.
  // Returns an extended table view showing all features for each (non-empty)
  // class.
  std::string GetLongformDiagnostics(
      absl::string_view model_key,
      absl::Span<const MaxEntFeature> features) const;

  // Returns true iff the model exists for the given key
  bool HasModel(absl::string_view model_key) const {
    marisa::Agent agent;
    agent.set_query(model_key);
    return model_keys_trie_->lookup(agent);
  }

  // Iterates over each model key.
  void EachModelKey(absl::FunctionRef<void(absl::string_view)> each_fn) const {
    marisa::Agent agent;
    agent.set_query("");
    while (model_keys_trie_->predictive_search(agent))
      each_fn(agent.key().str());
  }

  // Iterates over each class of each model.
  void EachClass(absl::FunctionRef<void(absl::string_view)> each_fn) const {
    for (const auto* model_data : *models_)
      for (const auto* str : *model_data->classes())
        each_fn(absl::string_view(str->c_str(), str->size()));
  }

  // Visible for use during training.
  // TODO: Expose SingleModelClassifier instead.
  static void ToFeatureVector(absl::Span<const MaxEntFeature> features,
                              const FeatureIndexer& fi, std::size_t class_index,
                              std::size_t num_classes, std::string* str_buf,
                              IndexedFloatFeatureVector* out);
  static void ToFeatureVector(absl::Span<const OwnedMaxEntFeature> features,
                              const FeatureIndexer& fi, std::size_t class_index,
                              std::size_t num_classes, std::string* str_buf,
                              IndexedFloatFeatureVector* out);

 private:
  class SingleModelClassifier {
   public:
    SingleModelClassifier(const MaxEntClassifierModelData& model_data,
                          const FeatureIndexer& fi)
        : model_data_(model_data),
          fi_(fi),
          num_classes_(model_data_.classes()->size()) {}

    absl::string_view Classify(absl::Span<const MaxEntFeature> features) const;

    void Classify(absl::Span<const MaxEntFeature> features,
                  std::vector<Hypothesis>* hypotheses) const;

    std::vector<MaxEntClassDiagnostic> DiagnosticData(
        absl::Span<const MaxEntFeature> features) const;

   private:
    absl::string_view class_str(std::size_t i) const;

    const MaxEntClassifierModelData& model_data_;
    const FeatureIndexer& fi_;
    const std::size_t num_classes_;
  };

  explicit MaxEntClassifier(const MaxEntClassifierData* data,
                            absl::Status* status);
  absl::Status Init(const MaxEntClassifierData* data);

  std::optional<SingleModelClassifier> GetModelClassifier(
      absl::string_view key) const;

  std::unique_ptr<marisa::Trie> model_keys_trie_;
  const flatbuffers::Vector<flatbuffers::Offset<MaxEntClassifierModelData>>*
      models_;
  std::unique_ptr<FeatureIndexersArray> feature_indexers_;
};

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_MAXENT_MAXENT_CLASSIFIER_H_
