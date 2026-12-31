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

#include "subako_nlp/maxent/training/maxent_trainer.h"

#include <cmath>
#include <string>
#include <vector>

#include "absl/functional/function_ref.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/maxent/maxent_example.h"
#include "subako_nlp/maxent/maxent_feature.h"

namespace subako_nlp::maxent {
namespace {

struct EmoticonExample {
  std::string text;
  std::string label;
};

std::vector<MaxEntExample> ToMaxEntExamples(
    absl::Span<const EmoticonExample> examples,
    absl::FunctionRef<std::vector<OwnedMaxEntFeature>(const std::string&)> fn) {
  std::vector<MaxEntExample> result;
  result.reserve(examples.size());
  for (const auto& ex : examples) result.push_back({ex.label, fn(ex.text)});
  return result;
}

const char* bool_str(bool val) { return val ? "yes" : "no"; }

TEST(TrainMaxEntModelTest, Binary) {
  const std::vector<EmoticonExample> training_data = {
      {":)", "emoticon"},  {":(", "emoticon"}, {":-)", "emoticon"},
      {":-(", "emoticon"}, {":D", "emoticon"}, {":'(", "emoticon"},
      {":", "other"},      {".", "other"},     {"?", "other"},
      {"!?", "other"},     {"(", "other"},     {")", "other"},
      {"!!", "other"},
  };
  const auto features_fn = [](const std::string& text) {
    return std::vector<OwnedMaxEntFeature>{
        {{"first_char", text.substr(0, 1)}},
        {{"length", absl::StrCat(text.size())}},
        {{"has_paren",
          bool_str(text.find_first_of("()") != std::string::npos)}},
    };
  };
  ABSL_ASSERT_OK_AND_ASSIGN(
      auto train_result,
      TrainMaxEntModel(MaxEntTrainingParams{.learning_rate = 1,
                                            .l1_regularization_strength = 4},
                       ToMaxEntExamples(training_data, features_fn)));
  EXPECT_EQ(train_result.num_weights, 12);
  EXPECT_EQ(train_result.num_nonzero_weights(), 10);
  EXPECT_EQ(train_result.resubstitution_eval.correct, training_data.size());
  EXPECT_EQ(train_result.resubstitution_eval.wrong, 0);
}

TEST(TrainMaxEntModelTest, BinaryLossIncludesSecondClass) {
  // With strong L1 regularization, all weights stay zero so every example is
  // predicted with p = 0.5 and contributes -log(0.5) = log(2) to total_loss.
  const std::vector<MaxEntExample> examples = {
      {.label = "a"},
      {.label = "b"},
      {.label = "b"},
  };
  ABSL_ASSERT_OK_AND_ASSIGN(auto train_result,
                            TrainMaxEntModel(
                                MaxEntTrainingParams{
                                    .learning_rate = 1.0f,
                                    .l1_regularization_strength = 10.0f,
                                    .fail_if_always_predicts_same_class = false,
                                    .class_order = {"a", "b"},
                                },
                                examples));
  EXPECT_EQ(train_result.num_nonzero_weights(), 0);
  EXPECT_NEAR(train_result.total_loss, 3.0f * std::log(2.0f), 1e-5f);
}

TEST(TrainMaxEntModelTest, MultiClass) {
  const std::vector<EmoticonExample> training_data = {
      {":)", "happy"}, {":(", "sad"},   {":-)", "happy"}, {":-(", "sad"},
      {":D", "happy"}, {":'(", "sad"},  {":", "other"},   {".", "other"},
      {"?", "other"},  {"!?", "other"}, {"(", "other"},   {")", "other"},
      {"!!", "other"},
  };
  const auto features_fn = [](const std::string& text) {
    return std::vector<OwnedMaxEntFeature>{
        {{"first_char", text.substr(0, 1)}},
        {{"length", absl::StrCat(text.size())}},
        {{"has_paren",
          bool_str(text.find_first_of("()") != std::string::npos)}},
        {{"last_char", text.substr(text.size() - 1)}}};
  };
  ABSL_ASSERT_OK_AND_ASSIGN(
      auto train_result,
      TrainMaxEntModel(MaxEntTrainingParams{.learning_rate = 1,
                                            .l1_regularization_strength = 4},
                       ToMaxEntExamples(training_data, features_fn)));
  EXPECT_EQ(train_result.num_weights, 57);
  EXPECT_EQ(train_result.num_nonzero_weights(), 34);
  EXPECT_EQ(train_result.resubstitution_eval.correct, training_data.size());
  EXPECT_EQ(train_result.resubstitution_eval.wrong, 0);
}

}  // namespace
}  // namespace subako_nlp::maxent
