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

#include "subako_nlp/maxent/maxent_classifier.h"

#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "flatbuffers/string.h"
#include "gloop/util/gtl/comparator.h"
#include "gloop/util/status/ret_check.h"
#include "gloop/util/status/return.h"
#include "marisa/agent.h"
#include "marisa/trie.h"
#include "subako_nlp/debug/table.h"
#include "subako_nlp/maxent/maxent_classifier_data.lite.fbs.h"
#include "subako_nlp/maxent/maxent_feature.h"
#include "subako_nlp/structured_perceptron/feature.h"
#include "subako_nlp/structured_perceptron/feature_indexer.h"

namespace subako_nlp {

namespace {

struct OptionalFloatFormatter {
  explicit OptionalFloatFormatter(std::string default_value = "n/a")
      : default_value(std::move(default_value)) {}

  std::string operator()(std::optional<float> maybe_float) const {
    if (!maybe_float.has_value()) {
      return default_value;
    }
    if (maybe_float == 0.0) {
      return "0";
    }

    return absl::StrFormat("%.1f", maybe_float.value());
  }

  std::string default_value;
};

struct FeatureScoreFormatter {
  explicit FeatureScoreFormatter(const OptionalFloatFormatter& float_formatter)
      : float_formatter(float_formatter) {}

  void operator()(
      std::string* out,
      const std::pair<MaxEntFeature, std::optional<float>>& value) const {
    absl::StrAppend(out, "\"", std::string(value.first),
                    "\"=", float_formatter(value.second));
  }

  const OptionalFloatFormatter& float_formatter;
};

// A functor that returns the absolute second value of an object.
struct SecondAbsolute {
  template <class P>
  typename P::second_type operator()(const P& pair) const {
    if (!pair.second.has_value()) {
      return std::nullopt;
    }
    return std::fabs(pair.second.value());
  }
};

// A functor that returns the first value of an object as a string.
struct FirstAsString {
  template <class P>
  std::string operator()(const P& pair) const {
    return std::string(pair.first);
  }
};

template <class T>
std::vector<T> Filtered(const std::vector<T>& data,
                        std::function<bool(const T&)> condition) {
  std::vector<T> filtered;
  absl::c_copy_if(data, std::back_inserter(filtered), condition);
  return filtered;
}

bool FeatureHasValue(
    const std::pair<MaxEntFeature, std::optional<float>>& feature) {
  return feature.second.has_value();
}

bool ClassHasFeatures(const MaxEntClassDiagnostic& diagnostic) {
  return !diagnostic.features.empty();
}

}  // namespace

void MaxEntClassDiagnosticShortFormatter::operator()(
    std::string* out, const MaxEntClassDiagnostic& diagnostic) const {
  const OptionalFloatFormatter float_formatter;
  std::vector<std::pair<MaxEntFeature, std::optional<float>>>
      relevant_features =
          Filtered<std::pair<MaxEntFeature, std::optional<float>>>(
              diagnostic.features, FeatureHasValue);
  absl::c_sort(
      relevant_features,
      gtl::ChainComparators(gtl::OrderBy<SecondAbsolute, gtl::Greater>(),
                            gtl::OrderBy<FirstAsString, gtl::Less>()));
  absl::StrAppend(out, diagnostic.classname, "=",
                  float_formatter(diagnostic.score),
                  " bias=", float_formatter(diagnostic.bias));
  if (!relevant_features.empty()) {
    absl::StrAppend(out, " ",
                    absl::StrJoin(relevant_features, " ",
                                  FeatureScoreFormatter(float_formatter)));
  }
}

void MaxEntClassDiagnosticLongFormatter::operator()(
    std::string* out, const MaxEntClassDiagnostic& diagnostic) const {
  const OptionalFloatFormatter float_formatter("-");
  std::vector<std::vector<std::string>> feature_rows;
  constexpr int kNumExtraRows = 3;  // Bias + sum line + Total
  feature_rows.reserve(diagnostic.features.size() + kNumExtraRows);

  for (const auto& feature_and_score : diagnostic.features) {
    const MaxEntFeature& feature = feature_and_score.first;
    const std::optional<float>& score = feature_and_score.second;
    std::string name = feature.debug_name();
    std::string value = feature.debug_value();

    feature_rows.push_back({name, value, float_formatter(score)});
  }

  feature_rows.push_back({"Bias", "", float_formatter(diagnostic.bias)});
  feature_rows.push_back({"", "", "-------"});
  feature_rows.push_back({"Total", "", float_formatter(diagnostic.score)});

  ABSL_ASSIGN_OR_RETURN(
      std::string table,
      AsTable(feature_rows, /*headers=*/{"Feature", "Value", "Score"}),
      _.With(status_macros::ReturnVoid()));

  absl::StrAppend(out,
                  absl::StrFormat("%s (score: %s)\n%s", diagnostic.classname,
                                  float_formatter(diagnostic.score), table));
}

namespace {

// Implementation of `str->string_view()` for Abseil string views.
absl::string_view FbStrView(const flatbuffers::String* str) {
  return absl::string_view(str->c_str(), str->size());
}

// Hypothesis comparator in the descending score order.
constexpr auto kOrderScoresDesc =
    gtl::ChainComparators(gtl::OrderBy<gtl::Second, gtl::Greater>(),
                          gtl::OrderBy<gtl::First, gtl::Less>());

}  // namespace

void MaxEntClassifier::ToFeatureVector(absl::Span<const MaxEntFeature> features,
                                       const FeatureIndexer& fi,
                                       std::size_t class_index,
                                       std::size_t num_classes,
                                       std::string* str_buf,
                                       IndexedFloatFeatureVector* out) {
  out->clear();
  out->reserve(features.size());
  MaxEntClassifierBiasFeatureKey(class_index, num_classes, str_buf);
  if (const auto id = fi.id(*str_buf);
      id != IndexedFloatFeature::kInvalidIndex) {
    out->push_back({id, 1.0f});
  }
  for (const auto& feature : features) {
    MaxEntClassifierFeatureKey(feature, class_index, num_classes, str_buf);
    if (const auto id = fi.id(*str_buf);
        id != IndexedFloatFeature::kInvalidIndex) {
      out->push_back({id, 1.0f});
    }
  }
}

void MaxEntClassifier::ToFeatureVector(
    absl::Span<const OwnedMaxEntFeature> features, const FeatureIndexer& fi,
    std::size_t class_index, std::size_t num_classes, std::string* str_buf,
    IndexedFloatFeatureVector* out) {
  out->clear();
  out->reserve(features.size());
  MaxEntClassifierBiasFeatureKey(class_index, num_classes, str_buf);
  if (const auto id = fi.id(*str_buf);
      id != IndexedFloatFeature::kInvalidIndex) {
    out->push_back({id, 1.0f});
  }
  for (const auto& feature : features) {
    MaxEntClassifierFeatureKey(feature, class_index, num_classes, str_buf);
    if (const auto id = fi.id(*str_buf);
        id != IndexedFloatFeature::kInvalidIndex) {
      out->push_back({id, 1.0f});
    }
  }
}

absl::StatusOr<MaxEntClassifier> MaxEntClassifier::Create(
    const MaxEntClassifierData* data) {
  absl::Status status;
  MaxEntClassifier result{data, &status};
  ABSL_RETURN_IF_ERROR(status);
  return result;
}

MaxEntClassifier::MaxEntClassifier(const MaxEntClassifierData* data,
                                   absl::Status* status) {
  *status = Init(data);
}

absl::Status MaxEntClassifier::Init(const MaxEntClassifierData* data) {
  RET_CHECK(data != nullptr);
  RET_CHECK(data->keys_index() != nullptr);
  RET_CHECK(data->models() != nullptr);

  model_keys_trie_ = std::make_unique<marisa::Trie>();
  model_keys_trie_->map(data->keys_index()->data(), data->keys_index()->size());

  const auto& models = *data->models();
  RET_CHECK_EQ(model_keys_trie_->size(), data->models()->size());
  ABSL_ASSIGN_OR_RETURN(
      feature_indexers_,
      FeatureIndexersArray::Make(models.size(), [&models](std::size_t i) {
        return models[i]->features();
      }));
  models_ = &models;

  return absl::OkStatus();
}

std::optional<MaxEntClassifier::SingleModelClassifier>
MaxEntClassifier::GetModelClassifier(absl::string_view key) const {
  marisa::Agent agent;
  agent.set_query(key);
  if (!model_keys_trie_->lookup(agent)) return std::nullopt;
  const auto id = agent.key().id();
  return SingleModelClassifier(*models_->Get(id), (*feature_indexers_)[id]);
}

absl::string_view MaxEntClassifier::Classify(
    absl::string_view model_key,
    absl::Span<const MaxEntFeature> features) const {
  const auto classifier = GetModelClassifier(model_key);
  if (!classifier.has_value()) return "";
  return classifier->Classify(features);
}

bool MaxEntClassifier::Classify(absl::string_view model_key,
                                absl::Span<const MaxEntFeature> features,
                                std::vector<Hypothesis>* hypotheses) const {
  const auto classifier = GetModelClassifier(model_key);
  if (!classifier.has_value()) return false;
  classifier->Classify(features, hypotheses);
  return true;
}

std::string MaxEntClassifier::GetDiagnostics(
    absl::string_view model_key,
    absl::Span<const MaxEntFeature> features) const {
  const auto classifier = GetModelClassifier(model_key);
  if (!classifier.has_value())
    return absl::StrCat("MaxEnt model \"", model_key, "\" not found");
  const auto diagnostics_data = classifier->DiagnosticData(features);
  if (diagnostics_data.empty())
    return absl::StrCat("No classes found for model \"", model_key, "\"");
  return absl::StrJoin(diagnostics_data, "\n",
                       MaxEntClassDiagnosticShortFormatter());
}

std::string MaxEntClassifier::GetLongformDiagnostics(
    absl::string_view model_key,
    absl::Span<const MaxEntFeature> features) const {
  const auto classifier = GetModelClassifier(model_key);
  if (!classifier.has_value())
    return absl::StrCat("MaxEnt model \"", model_key, "\" not found");
  const auto diagnostics_data = classifier->DiagnosticData(features);
  if (diagnostics_data.empty())
    return absl::StrCat("No classes found for model \"", model_key, "\"");

  // Filter to only classes with scores. This keeps us from showing an unhelpful
  // empty table.
  return absl::StrJoin(
      Filtered<MaxEntClassDiagnostic>(diagnostics_data, ClassHasFeatures),
      "\n\n", MaxEntClassDiagnosticLongFormatter());
}

absl::string_view MaxEntClassifier::SingleModelClassifier::class_str(
    std::size_t i) const {
  return FbStrView(model_data_.classes()->Get(i));
}

absl::string_view MaxEntClassifier::SingleModelClassifier::Classify(
    absl::Span<const MaxEntFeature> features) const {
  if (num_classes_ == 1) return class_str(0);
  std::string str_buf;
  IndexedFloatFeatureVector fv;
  std::size_t max_score_index = 0;
  if (num_classes_ > 2) {
    float max_score = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < num_classes_; ++i) {
      ToFeatureVector(features, fi_, i, num_classes_, &str_buf, &fv);
      const float score = fi_.Dot(fv);
      if (score >= max_score) {
        max_score = score;
        max_score_index = i;
      }
    }
  } else {
    ToFeatureVector(features, fi_, 0, num_classes_, &str_buf, &fv);
    max_score_index = fi_.Dot(fv) > 0.0f ? 0 : 1;
  }
  return class_str(max_score_index);
}

void MaxEntClassifier::SingleModelClassifier::Classify(
    absl::Span<const MaxEntFeature> features,
    std::vector<Hypothesis>* hypotheses) const {
  hypotheses->clear();
  hypotheses->reserve(num_classes_);
  std::string str_buf;
  IndexedFloatFeatureVector fv;
  if (num_classes_ > 2) {
    for (std::size_t i = 0; i < num_classes_; ++i) {
      ToFeatureVector(features, fi_, i, num_classes_, &str_buf, &fv);
      hypotheses->emplace_back(class_str(i), fi_.Dot(fv));
    }
  } else {
    ToFeatureVector(features, fi_, 0, num_classes_, &str_buf, &fv);
    hypotheses->emplace_back(class_str(0), fi_.Dot(fv));
    if (num_classes_ == 2) hypotheses->emplace_back(class_str(1), 0.0f);
  }
  absl::c_sort(*hypotheses, kOrderScoresDesc);
}

std::vector<MaxEntClassDiagnostic>
MaxEntClassifier::SingleModelClassifier::DiagnosticData(
    absl::Span<const MaxEntFeature> features) const {
  std::string str_buf;
  const auto build_class_diagnostic = [this, &str_buf,
                                       features](std::size_t class_index) {
    std::vector<std::pair<MaxEntFeature, std::optional<float>>>
        features_with_scores;

    MaxEntClassifierBiasFeatureKey(class_index, num_classes_, &str_buf);
    const auto bias_index = fi_.id(str_buf);
    const float bias = bias_index != IndexedFloatFeature::kInvalidIndex
                           ? fi_.GetWeight(bias_index)
                           : 0.0f;
    float score = bias;
    for (const auto& feature : features) {
      MaxEntClassifierFeatureKey(feature, class_index, num_classes_, &str_buf);
      const auto id = fi_.id(str_buf);
      if (id != IndexedFloatFeature::kInvalidIndex) {
        const float weight = fi_.GetWeight(id);
        score += weight;
        features_with_scores.emplace_back(feature, weight);
      } else {
        features_with_scores.emplace_back(feature, std::nullopt);
      }
    }
    return MaxEntClassDiagnostic(std::string(class_str(class_index)), score,
                                 bias, std::move(features_with_scores));
  };

  std::vector<MaxEntClassDiagnostic> result;
  if (num_classes_ > 2) {
    for (std::size_t i = 0; i < num_classes_; ++i)
      result.push_back(build_class_diagnostic(i));
  } else {
    result.push_back(build_class_diagnostic(0));
    if (num_classes_ == 2)
      result.push_back(
          MaxEntClassDiagnostic(std::string(class_str(1)), 0.0f, 0.0f, {}));
  }

  // Sort classes by score, highest first.
  absl::c_sort(
      result,
      gtl::ChainComparators(
          gtl::OrderBy(&MaxEntClassDiagnostic::score, gtl::Greater()),
          gtl::OrderBy(&MaxEntClassDiagnostic::classname, gtl::Less())));

  return result;
}

}  // namespace subako_nlp
