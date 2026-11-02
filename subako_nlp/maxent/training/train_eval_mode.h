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

#ifndef SUBAKO_NLP_MAXENT_TRAINING_TRAIN_EVAL_MODE_H_
#define SUBAKO_NLP_MAXENT_TRAINING_TRAIN_EVAL_MODE_H_

#include <string>

#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"

namespace subako_nlp {

enum class TrainEvalMode {
  // Train a model on the entire dataset.
  kTrain = 0,
  // Evaluate the given model on the given test set.
  kEval = 1,
  // Train a model on a training set, and evaluate it on a separate test set.
  kTrainAndEval = 2,
};

inline bool AbslParseFlag(absl::string_view text, TrainEvalMode* mode,
                          std::string* error) {
  if (text == "train") {
    *mode = TrainEvalMode::kTrain;
    return true;
  }
  if (text == "eval") {
    *mode = TrainEvalMode::kEval;
    return true;
  }
  if (text == "train_and_eval") {
    *mode = TrainEvalMode::kTrainAndEval;
    return true;
  }
  *error = absl::StrCat("unknown mode value ", text);
  return false;
}

inline std::string AbslUnparseFlag(TrainEvalMode mode) {
  switch (mode) {
    case TrainEvalMode::kTrain:
      return "train";
    case TrainEvalMode::kEval:
      return "eval";
    default:
      return absl::StrCat(mode);
  }
}

}  // namespace subako_nlp

#endif  // SUBAKO_NLP_MAXENT_TRAINING_TRAIN_EVAL_MODE_H_
