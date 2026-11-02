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

#include <iostream>
#include <string>
#include <vector>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "gloop/base/init_google.h"
#include "subako_nlp/maxent/maxent_classifier.h"
#include "subako_nlp/maxent/maxent_classifier_data.lite.fbs.h"
#include "subako_nlp/maxent/maxent_example.h"
#include "subako_nlp/maxent/maxent_feature.h"
#include "subako_nlp/maxent/training/maxent_trainer.h"
#include "subako_nlp/maxent/training/train.h"

// Train and test a simplistic model for emoticon identification using
// Subako NLP MaxEnt.
// See the Run() function.

namespace subako_nlp {

// Our raw training data is just snippets of punctuation labeled either
// "emoticon" or "other".

struct EmoticonExample {
  std::string text;
  std::string label;
};

std::vector<EmoticonExample> TrainingData() {
  return {
      {":)", "emoticon"},  {":(", "emoticon"}, {":-)", "emoticon"},
      {":-(", "emoticon"}, {":D", "emoticon"}, {":'(", "emoticon"},
      {":", "other"},      {".", "other"},     {"?", "other"},
      {"!?", "other"},     {"(", "other"},     {")", "other"},
      {"!!", "other"},
  };
}

// Generate features from the raw training data.
// In this case we use the first character of the text, its length, and whether
// the text contains a parenthesis.
std::vector<OwnedMaxEntFeature> ExtractFeatures(absl::string_view text) {
  return {
      {{"first_char", std::string(text.substr(0, 1))}},
      {{"length", absl::StrCat(text.size())}},
      {{"has_paren",
        text.find_first_of("()") != absl::string_view::npos ? "yes" : "no"}},
  };
}

// Converts EmoticonExamples to MaxEntExamples.
std::vector<MaxEntExample> ToMaxEntExamples(
    absl::Span<const EmoticonExample> examples) {
  std::vector<MaxEntExample> result;
  result.reserve(examples.size());
  for (const auto& ex : examples)
    result.push_back({ex.label, ExtractFeatures(ex.text)});
  return result;
}

absl::Status Run() {
  // Feature extraction.
  const std::vector<MaxEntExample> examples = ToMaxEntExamples(TrainingData());

  // Training.
  MaxEntTrainingParams training_params;
  training_params.learning_rate = 1;
  training_params.l1_regularization_strength = 1;

  ABSL_ASSIGN_OR_RETURN(
      MaxEntTrainAndEvaluateResult train_result,
      TrainMaxEntClassifier({{"model1", examples}}, training_params));

  // Final model result.
  AggregateMaxEntTrainMetrics metrics = train_result.train_metrics;

  std::cerr << "Metrics: \n" << metrics << "\n";

  // Evaluation on the training data.
  ABSL_ASSIGN_OR_RETURN(const auto classifier,
                        MaxEntClassifier::Create(GetMaxEntClassifierData(
                            train_result.data_fbb.GetBufferPointer())));
  for (const auto& example : examples) {
    const auto predicted =
        classifier.Classify("model1", AsMaxEntFeatures(example.features));
    std::cerr << "Classifying training example: " << example << "\n"
              << classifier.GetDiagnostics("model1",
                                           AsMaxEntFeatures(example.features))
              << "\n"
              << (predicted == example.label ? " ✅ correct\n" : " ❌ wrong\n");
  }

  return absl::OkStatus();
}

}  // namespace subako_nlp

int main(int argc, char** argv) {
  InitGoogle(absl::NullSafeStringView(argv[0]), &argc, &argv,
             /*remove_flags=*/true);
  QCHECK_OK(subako_nlp::Run());
}
