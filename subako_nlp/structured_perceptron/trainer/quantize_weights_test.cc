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

#include "subako_nlp/structured_perceptron/trainer/quantize_weights.h"

#include <cstdint>
#include <random>
#include <vector>

#include "absl/status/status_matchers.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"

#define EXPECT_NOT_OK(expression) \
  EXPECT_THAT(expression, ::testing::Not(::absl_testing::IsOk()))

namespace subako_nlp::quantization {
namespace {

using ::testing::ElementsAre;

TEST(QuantizerTest, BasicTest) {
  std::vector<float> weights;
  std::mt19937 gen(0);
  std::normal_distribution<> nd{0.0, 1.0};

  for (int i = 0; i < 100000; ++i) weights.push_back(nd(gen));

  std::vector<std::uint32_t> u8_index, u16_index;
  std::vector<float> u8_cb, u16_cb;
  EXPECT_NOT_OK(Quantize(weights, QuantizationType::NONE, &u8_index, &u8_cb));

  ABSL_EXPECT_OK(
      Quantize(weights, QuantizationType::FIXED8, &u8_index, &u8_cb));

  ABSL_EXPECT_OK(
      Quantize(weights, QuantizationType::FIXED16, &u16_index, &u16_cb));

  EXPECT_EQ(u8_index.size(), weights.size());
  EXPECT_EQ(u16_index.size(), weights.size());

  for (int i = 0; i < weights.size(); ++i) {
    EXPECT_NEAR(weights[i], u8_cb[u8_index[i]], 0.2);
    EXPECT_NEAR(weights[i], u16_cb[u16_index[i]], 0.05);
  }
}

TEST(QuantizerTest, FewWeightsTest) {
  std::vector<std::uint32_t> index;
  std::vector<float> cb;
  ABSL_EXPECT_OK(Quantize({0.0f}, QuantizationType::FIXED8, &index, &cb));
  EXPECT_THAT(cb, ElementsAre(0.0f));
  ABSL_EXPECT_OK(Quantize({0.0f}, QuantizationType::FIXED16, &index, &cb));
  EXPECT_THAT(cb, ElementsAre(0.0f));
}

TEST(QuantizerTest, EmptyWeightsTest) {
  std::vector<std::uint32_t> index = {123};
  std::vector<float> cb = {4.56f};

  ABSL_EXPECT_OK(Quantize({}, QuantizationType::FIXED8, &index, &cb));
  EXPECT_TRUE(index.empty());
  EXPECT_TRUE(cb.empty());

  index = {123};
  cb = {4.56f};
  ABSL_EXPECT_OK(Quantize({}, QuantizationType::FIXED16, &index, &cb));
  EXPECT_TRUE(index.empty());
  EXPECT_TRUE(cb.empty());
}

TEST(QuantizerTest, FewerUniqueWeightsTest) {
  std::vector<std::uint32_t> index;
  std::vector<float> cb;

  // 3 unique values: 1.0, 2.0, 3.0
  std::vector<float> weights = {1.0f, 2.0f, 3.0f, 1.0f, 2.0f, 3.0f};

  ABSL_EXPECT_OK(Quantize(weights, QuantizationType::FIXED8, &index, &cb));
  EXPECT_EQ(cb.size(), 3);
  EXPECT_THAT(cb, ElementsAre(1.0f, 2.0f, 3.0f));
  EXPECT_EQ(index.size(), weights.size());
  for (int i = 0; i < weights.size(); ++i) {
    EXPECT_EQ(weights[i], cb[index[i]]);
  }

  index.clear();
  cb.clear();
  ABSL_EXPECT_OK(Quantize(weights, QuantizationType::FIXED16, &index, &cb));
  EXPECT_EQ(cb.size(), 3);
  EXPECT_THAT(cb, ElementsAre(1.0f, 2.0f, 3.0f));
  EXPECT_EQ(index.size(), weights.size());
  for (int i = 0; i < weights.size(); ++i) {
    EXPECT_EQ(weights[i], cb[index[i]]);
  }
}

TEST(QuantizerTest, RevivesDeadClustersOnSkewedDistribution) {
  // Dense mass near zero plus distant outliers and multi-modal clusters,
  // where Lloyd iterations can otherwise leave centroids empty.
  std::vector<float> weights;
  std::mt19937 gen(42);
  std::normal_distribution<float> dense{0.0f, 0.01f};
  std::normal_distribution<float> wide{5.0f, 2.0f};
  for (int i = 0; i < 10000; ++i) weights.push_back(dense(gen));
  for (int i = 0; i < 1000; ++i) weights.push_back(wide(gen));
  weights.push_back(-50.0f);
  weights.push_back(50.0f);

  std::vector<std::uint32_t> index;
  std::vector<float> cb;
  ABSL_ASSERT_OK(Quantize(weights, QuantizationType::FIXED8, &index, &cb));
  ASSERT_EQ(cb.size(), 256);
  ASSERT_EQ(index.size(), weights.size());

  std::vector<int> counts(cb.size(), 0);
  double mse = 0.0;
  for (int i = 0; i < weights.size(); ++i) {
    ASSERT_LT(index[i], cb.size());
    ++counts[index[i]];
    const double diff = static_cast<double>(weights[i]) - cb[index[i]];
    mse += diff * diff;
  }
  mse /= weights.size();

  int dead_count = 0;
  for (const int count : counts) {
    if (count == 0) ++dead_count;
  }
  EXPECT_EQ(dead_count, 0);
  EXPECT_LT(mse, 1e-4);
}

}  // namespace
}  // namespace subako_nlp::quantization
