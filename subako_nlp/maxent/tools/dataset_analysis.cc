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

#include "subako_nlp/maxent/tools/dataset_analysis.h"

#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "subako_nlp/maxent/maxent_example.h"

namespace subako_nlp {

void LogContradictoryMaxEntExamples(
    absl::Span<const std::pair<std::string, std::vector<MaxEntExample>>>
        maxent_examples,
    std::ostream& out) {
  for (const auto& it : maxent_examples) {
    LogContradictoryMaxEntExamplesForModel(it.first, it.second);
  }
}

void LogContradictoryMaxEntExamplesForModel(
    absl::string_view model_key,
    const std::vector<MaxEntExample>& maxent_examples, std::ostream& out) {
  const ContradictoryExamples<MaxEntExample> contradictory_examples =
      GetContradictoryMaxEntExamples<MaxEntExample>(maxent_examples,
                                                    maxent_examples);
  if (contradictory_examples.count == 0) return;
  out << "[" << model_key << "] " << contradictory_examples.count
      << " contradictory examples" << '\n';
  for (const auto& examples_for_features : contradictory_examples.data) {
    out << "\t" << examples_for_features.features << "\n";
    for (const auto& examples_for_label : examples_for_features.data) {
      out << "\t\t" << examples_for_label.label << "\t"
          << examples_for_label.examples.size() << "\n";
    }
  }
  out.flush();
}

}  // namespace subako_nlp
