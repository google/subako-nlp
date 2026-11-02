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

#include "subako_nlp/structured_perceptron/trainer/prune_weights.h"

#include <cstdint>
#include <vector>

#include "absl/status/status_matchers.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"

namespace subako_nlp {
namespace {

using ::testing::ElementsAre;

TEST(PruneWeights, PruneOneFourthTest) {
  const std::vector<uint32_t> keys{1, 2, 3, 4, 5, 6, 7, 8};
  const std::vector<float> weights{0.1f, 0.2f, 0.3f, 0.4f,
                                   0.5f, 0.6f, 0.7f, 0.8f};
  std::vector<uint32_t> out_keys;
  std::vector<float> out_weights;
  auto keys_iterator = keys.begin();
  ABSL_ASSERT_OK(PruneWeights(
      0.25f, weights,
      /*key_fn=*/[&keys_iterator]() { return *keys_iterator; },
      /*next_key_fn=*/[&keys_iterator]() { ++keys_iterator; }, out_keys,
      out_weights));
  EXPECT_THAT(out_keys, ElementsAre(3, 4, 5, 6, 7, 8));
  EXPECT_THAT(out_weights, ElementsAre(0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f));
}

TEST(PruneWeights, PruneOneThirdTest) {
  const std::vector<uint32_t> keys{1, 2, 3, 4, 5, 6, 7, 8, 9};
  const std::vector<float> weights{0.1f, 0.2f, 0.3f, 0.4f, 0.5f,
                                   0.6f, 0.7f, 0.8f, 0.9f};
  std::vector<uint32_t> out_keys;
  std::vector<float> out_weights;
  auto keys_iterator = keys.begin();
  ABSL_ASSERT_OK(PruneWeights(
      0.33f, weights,
      /*key_fn=*/[&keys_iterator]() { return *keys_iterator; },
      /*next_key_fn=*/[&keys_iterator]() { ++keys_iterator; }, out_keys,
      out_weights));
  EXPECT_THAT(out_keys, ElementsAre(3, 4, 5, 6, 7, 8, 9));
  EXPECT_THAT(out_weights,
              ElementsAre(0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f));
}

TEST(PruneWeights, EmptyWeightsTest) {
  std::vector<uint32_t> out_keys;
  std::vector<float> out_weights;
  ABSL_ASSERT_OK(PruneWeights(
      0.25f, /*weights=*/std::vector<float>{},
      /*key_fn=*/[]() { return 0; },
      /*next_key_fn=*/[]() {}, out_keys, out_weights));
  EXPECT_TRUE(out_keys.empty());
  EXPECT_TRUE(out_weights.empty());
}

TEST(PruneWeights, KeepZeroElementsTest) {
  const std::vector<uint32_t> keys{1, 2, 3, 4, 5, 6, 7, 8};
  const std::vector<float> weights{0.1f, 0.2f, 0.3f, 0.4f,
                                   0.5f, 0.6f, 0.7f, 0.8f};
  std::vector<uint32_t> out_keys;
  std::vector<float> out_weights;
  auto keys_iterator = keys.begin();
  // Under keep_ratio = 1.0f - prune_ratio = 0.95f,
  // Inside FindThreshold: ratio = 0.95f, k = (1.0 - 0.95) * 8 = 0.4 -> 0.
  // k == 0 is triggered, so FindThreshold returns max_abs_w = 0.8f.
  // Any std::fabs(w) <= max_abs_w is skipped. So ALL elements are pruned.
  ABSL_ASSERT_OK(PruneWeights(
      0.05f, weights,
      /*key_fn=*/[&keys_iterator]() { return *keys_iterator; },
      /*next_key_fn=*/[&keys_iterator]() { ++keys_iterator; }, out_keys,
      out_weights));
  EXPECT_TRUE(out_keys.empty());
  EXPECT_TRUE(out_weights.empty());
}

TEST(PruneWeights, InvalidPruneRatioTest) {
  std::vector<uint32_t> out_keys;
  std::vector<float> out_weights;
  EXPECT_FALSE(PruneWeights(
                   0.0f, std::vector<float>{1.0f},
                   /*key_fn=*/[]() { return 0; },
                   /*next_key_fn=*/[]() {}, out_keys, out_weights)
                   .ok());
  EXPECT_FALSE(PruneWeights(
                   -0.5f, std::vector<float>{1.0f},
                   /*key_fn=*/[]() { return 0; },
                   /*next_key_fn=*/[]() {}, out_keys, out_weights)
                   .ok());
}

}  // namespace
}  // namespace subako_nlp
