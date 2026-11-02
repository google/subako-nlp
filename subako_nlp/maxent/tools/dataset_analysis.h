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

#ifndef SUBAKO_NLP_MAXENT_TOOLS_DATASET_ANALYSIS_H_
#define SUBAKO_NLP_MAXENT_TOOLS_DATASET_ANALYSIS_H_

#include <cstddef>
#include <iosfwd>
#include <iostream>
#include <ostream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/functional/function_ref.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "gloop/util/gtl/comparator.h"
#include "gloop/util/gtl/iterator_adaptors.h"
#include "subako_nlp/maxent/maxent_example.h"

namespace subako_nlp {

// `OriginalExample` is the type of the example the `MaxEntExample` is derived
// from.
template <typename OriginalExample>
struct ContradictoryExample {
  const OriginalExample* original;
  const MaxEntExample* example;
};

// `OriginalExample` is the type of the example the `MaxEntExample` is derived
// from.
template <typename OriginalExample>
struct ContradictoryExamplesForLabel {
  std::string label;
  std::vector<ContradictoryExample<OriginalExample>> examples;
};

// `OriginalExample` is the type of the example the `MaxEntExample` is derived
// from.
template <typename OriginalExample>
struct ContradictoryExamplesForFeatureSet {
  std::string features;
  std::vector<ContradictoryExamplesForLabel<OriginalExample>> data;
};

// `OriginalExample` is the type of the example the `MaxEntExample` is derived
// from.
template <typename OriginalExample>
struct ContradictoryExamples {
  std::size_t count;
  std::vector<ContradictoryExamplesForFeatureSet<OriginalExample>> data;
};

// `OriginalExample` is the type of the example the `MaxEntExample` is derived
// from.
// `OriginalContainer` is the type of the container of `OriginalExample`s.
// `MaxEntContainer` is the type of the container of `MaxEntExamples`s.
template <typename OriginalExample, typename OriginalContainer,
          typename MaxEntContainer>
ContradictoryExamples<OriginalExample> GetContradictoryMaxEntExamples(
    OriginalContainer&& original_container,
    MaxEntContainer&& maxent_container) {
  absl::flat_hash_map<
      std::string,
      absl::flat_hash_map<
          /*label*/ absl::string_view,
          std::vector<std::pair<const OriginalExample*, const MaxEntExample*>>>>
      features_to_examples;
  {
    auto original_it = original_container.begin();
    for (const MaxEntExample& x : maxent_container) {
      features_to_examples[absl::StrJoin(x.features, " ",
                                         absl::StreamFormatter())][x.label]
          .emplace_back(&(*original_it), &x);
      ++original_it;
    }
  }

  ContradictoryExamples<OriginalExample> result = {0, {}};
  absl::flat_hash_map<
      /*features*/ std::string,
      absl::flat_hash_map</*label*/ std::string,
                          std::vector<ContradictoryExample<OriginalExample>>>>
      result_map;
  for (const auto& [features, label_to_examples] : features_to_examples) {
    if (label_to_examples.size() < 2) continue;
    for (const auto& [label, examples] : label_to_examples) {
      result.count += examples.size();
      auto& result_examples = result_map[features][label];
      for (const auto [original, maxent] : examples) {
        result_examples.push_back(
            ContradictoryExample<OriginalExample>{original, maxent});
      }
    }
  }

  result.data.reserve(result_map.size());
  for (auto& [key, values] : result_map) {
    std::vector<ContradictoryExamplesForLabel<OriginalExample>> label_examples;
    label_examples.reserve(values.size());
    for (auto& [label, examples] : values) {
      label_examples.push_back(ContradictoryExamplesForLabel<OriginalExample>{
          label, std::move(examples)});
    }
    absl::c_sort(
        label_examples,
        gtl::OrderBy(&ContradictoryExamplesForLabel<OriginalExample>::label));
    result.data.push_back(ContradictoryExamplesForFeatureSet<OriginalExample>{
        key, std::move(label_examples)});
  }
  absl::c_sort(
      result.data,
      gtl::OrderBy(
          &ContradictoryExamplesForFeatureSet<OriginalExample>::features));

  return result;
}

void LogContradictoryMaxEntExamples(
    absl::Span<const std::pair<std::string, std::vector<MaxEntExample>>>
        maxent_examples,
    std::ostream& out = std::cerr);

void LogContradictoryMaxEntExamplesForModel(
    absl::string_view model_key,
    const std::vector<MaxEntExample>& maxent_examples,
    std::ostream& out = std::cerr);

// `OriginalExample` is the type of the example the `MaxEntExample` is derived
// from.
// `OriginalContainer` is the type of the container of `OriginalExample`s.
// `MaxEntContainer` is the type of the container of `MaxEntExamples`s.
template <typename OriginalExample, typename OriginalContainer,
          typename MaxEntContainer>
void LogContradictoryMaxEntExamplesForModel(
    absl::string_view model_key, MaxEntContainer&& maxent_examples,
    OriginalContainer&& original_examples,
    absl::FunctionRef<std::string(const OriginalExample&)> example_to_string_fn,
    std::ostream& out) {
  const auto contradictory_examples =
      GetContradictoryMaxEntExamples<OriginalExample>(
          std::forward<OriginalContainer>(original_examples),
          std::forward<MaxEntContainer>(maxent_examples));
  if (contradictory_examples.count == 0) return;
  out << "[" << model_key << "] " << contradictory_examples.count
      << " contradictory examples" << std::endl;
  for (const auto& examples_for_features : contradictory_examples.data) {
    out << "\t" << examples_for_features.features << "\n";
    for (const auto& examples_for_label : examples_for_features.data) {
      out << "\t\t" << examples_for_label.label << "\t"
          << examples_for_label.examples.size() << "\n";
      for (const auto ex : examples_for_label.examples) {
        std::string example_str = example_to_string_fn(*ex.original);
        absl::StrReplaceAll({{"\t", "\\t"}}, &example_str);
        out << "\t\t\t" << example_str << "\n";
      }
    }
  }
  out.flush();
}

template <typename Example>
void LogContradictoryMaxEntExamplesWithOriginalPairs(
    std::vector<
        std::pair<std::string,
                  std::vector<std::pair<const Example*, const MaxEntExample*>>>>
        list,
    absl::FunctionRef<std::string(const Example&)> example_to_string_fn,
    std::ostream& out = std::cerr) {
  for (const auto& [key, pairs] : list) {
    const auto key_view = gtl::key_view(pairs);
    LogContradictoryMaxEntExamplesForModel(key, gtl::deref_second_view(pairs),
                                           gtl::deref_view(key_view),
                                           example_to_string_fn, std::cerr);
  }
}

template <typename Example, typename ExamplesMap>
void LogContradictoryMaxEntExamplesWithOriginalMap(
    ExamplesMap original_model_examples,
    std::vector<std::pair<std::string, std::vector<MaxEntExample>>>
        maxent_examples,
    absl::FunctionRef<std::string(const Example&)> example_to_string_fn,
    std::ostream& out = std::cerr) {
  for (const auto& it : maxent_examples) {
    LogContradictoryMaxEntExamplesForModel(it.first, it.second,
                                           original_model_examples.at(it.first),
                                           example_to_string_fn, std::cerr);
  }
}

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_MAXENT_TOOLS_DATASET_ANALYSIS_H_
