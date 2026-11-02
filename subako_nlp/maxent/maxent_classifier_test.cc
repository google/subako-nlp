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

#include <fstream>
#include <ios>
#include <iterator>
#include <string>
#include <vector>

#include "absl/log/check.h"
#include "absl/status/status_matchers.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/maxent/maxent_classifier_data.lite.fbs.h"
#include "subako_nlp/maxent/maxent_feature.h"

namespace subako_nlp {
namespace {

using ::testing::_;
using ::testing::ElementsAre;
using ::testing::Ge;
using ::testing::Pair;

constexpr char kDataPath[] =
    "subako_nlp/maxent/testdata/maxent_classifier_data.bin";

const std::string& ModelBuffer() {
  static const std::string* const kData = []() {
    std::ifstream file(kDataPath, std::ios::binary);
    QCHECK(file.is_open()) << "Failed to open " << kDataPath;
    return new std::string(std::istreambuf_iterator<char>(file),
                           std::istreambuf_iterator<char>());
  }();
  return *kData;
}

const MaxEntClassifierData* ModelData() {
  return GetMaxEntClassifierData(ModelBuffer().data());
}

TEST(MaxEntClassifierTest, BasicTest) {
  ABSL_ASSERT_OK_AND_ASSIGN(const auto classifier,
                            MaxEntClassifier::Create(ModelData()));

  std::vector<MaxEntFeature> features;
  std::vector<MaxEntClassifier::Hypothesis> hypotheses;

  // Lookup with unknown model key.
  EXPECT_EQ("", classifier.Classify("foobar", features));

  // Lookup with unknown features, but known model key.
  features.push_back(ParseMaxEntFeature("WL1:barr").value());
  features.push_back(ParseMaxEntFeature("WR1:bazz").value());
  EXPECT_EQ("read_past", classifier.Classify("read", features));

  // Feature bias towards bass_mus.
  features.clear();
  features.push_back(ParseMaxEntFeature("WR1:fishermen").value());
  EXPECT_TRUE(classifier.Classify("bass", features, &hypotheses));
  EXPECT_THAT(hypotheses,
              ElementsAre(Pair("bass_zoo", _), Pair("bass_mus", _)));
  if (hypotheses.size() >= 2) {
    EXPECT_THAT(hypotheses.front().second, Ge(hypotheses.back().second));
  }
  EXPECT_EQ("bass_zoo", classifier.Classify("bass", features));

  // Feature bundle intended to strongly bias towards musical sense.
  features.clear();
  features.push_back(ParseMaxEntFeature("WR1:guitar").value());
  EXPECT_TRUE(classifier.Classify("bass", features, &hypotheses));
  EXPECT_THAT(hypotheses,
              ElementsAre(Pair("bass_mus", _), Pair("bass_zoo", _)));
  if (hypotheses.size() >= 2) {
    EXPECT_THAT(hypotheses.front().second, Ge(hypotheses.back().second));
  }
  EXPECT_EQ("bass_mus", classifier.Classify("bass", features));
}

}  // namespace
}  // namespace subako_nlp
