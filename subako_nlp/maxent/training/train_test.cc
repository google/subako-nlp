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

#include <string>
#include <utility>
#include <vector>

#include "absl/functional/function_ref.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/maxent/maxent_classifier.h"
#include "subako_nlp/maxent/maxent_classifier_data.lite.fbs.h"
#include "subako_nlp/maxent/maxent_example.h"
#include "subako_nlp/maxent/maxent_feature.h"
#include "subako_nlp/maxent/training/maxent_trainer.h"

namespace subako_nlp {
namespace {

struct EmoticonExample {
  std::string text;
  std::string label;
};

const char* bool_str(bool val) { return val ? "yes" : "no"; }

TEST(TrainMaxEntClassifierTest, Basic) {
  const std::vector<std::pair<std::string, std::vector<EmoticonExample>>>
      training_data{{"emoticon",
                     {{{":)", "emoticon"},
                       {":(", "emoticon"},
                       {":-)", "emoticon"},
                       {":-(", "emoticon"},
                       {":D", "emoticon"},
                       {":'(", "emoticon"},
                       {":", "other"},
                       {".", "other"},
                       {"?", "other"},
                       {"!?", "other"},
                       {"(", "other"},
                       {")", "other"},
                       {"!!", "other"}}}},
                    {"sentiment",
                     {{{":)", "happy"},
                       {":(", "sad"},
                       {":-)", "happy"},
                       {":-(", "sad"},
                       {":D", "happy"},
                       {":'(", "sad"},
                       {":", "other"},
                       {".", "other"},
                       {"?", "other"},
                       {"!?", "other"},
                       {"(", "other"},
                       {")", "other"},
                       {"!!", "other"}}}}};
  const auto features_fn = [](const std::string& text) {
    return std::vector<OwnedMaxEntFeature>{
        {{"first_char", text.substr(0, 1)}},
        {{"length", absl::StrCat(text.size())}},
        {{"has_paren",
          bool_str(text.find_first_of("()") != std::string::npos)}},
        {{"last_char", text.substr(text.size() - 1)}}};
  };
  ABSL_ASSERT_OK_AND_ASSIGN(
      const auto result,
      TrainMaxEntClassifier(
          ToMaxEntExamplesPerModel<EmoticonExample>(
              training_data,
              [&](const EmoticonExample& example)
                  -> absl::StatusOr<MaxEntExample> {
                return MaxEntExample{example.label, features_fn(example.text)};
              }),
          MaxEntTrainingParams{.learning_rate = 1,
                               .l1_regularization_strength = 4}));

  EXPECT_EQ(result.train_metrics.num_examples,
            training_data[0].second.size() + training_data[1].second.size());
  EXPECT_EQ(result.train_metrics.avg_resubstitution_acc, 1.0f);

  ABSL_ASSERT_OK_AND_ASSIGN(const auto classifier,
                            MaxEntClassifier::Create(GetMaxEntClassifierData(
                                result.data_fbb.GetBufferPointer())));

  EXPECT_TRUE(classifier.HasModel("emoticon"));
  EXPECT_TRUE(classifier.HasModel("sentiment"));

  {
    const auto features = features_fn(":=)");
    EXPECT_EQ(classifier.Classify("sentiment", AsMaxEntFeatures(features)),
              "happy");
    EXPECT_EQ(classifier.Classify("emoticon", AsMaxEntFeatures(features)),
              "emoticon");
  }
  {
    const auto features = features_fn(";");
    EXPECT_EQ(classifier.Classify("sentiment", AsMaxEntFeatures(features)),
              "other");
    EXPECT_EQ(classifier.Classify("emoticon", AsMaxEntFeatures(features)),
              "other");
  }
}

}  // namespace
}  // namespace subako_nlp
