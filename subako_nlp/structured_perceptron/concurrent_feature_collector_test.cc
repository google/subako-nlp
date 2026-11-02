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

#include "subako_nlp/structured_perceptron/concurrent_feature_collector.h"

#include <cstdint>
#include <memory>
#include <utility>

#include "absl/status/status_matchers.h"
#include "gloop/thread/fiber/contrib/bounded_bundle/bounded_bundle.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/structured_perceptron/feature.h"
#include "subako_nlp/structured_perceptron/feature_indexer.lite.fbs.h"
#include "subako_nlp/structured_perceptron/mutable_feature_weights.h"

namespace subako_nlp {
namespace {

TEST(ConcurrentFeatureCollectorTest, BasicCollectAndConvert) {
  ConcurrentFeatureCollector collector(FeatureIndexerHashFunction::FARMHASH32);

  // Initial collection.
  collector.idFromFingerprint(10);
  collector.idFromFingerprint(20);
  collector.idFromFingerprint(10);  // duplicate in same thread

  EXPECT_GE(collector.ApproximateSize(), 2);

  ABSL_ASSERT_OK_AND_ASSIGN(auto weights,
                            std::move(collector).ToMutableFeatureWeights());

  EXPECT_EQ(weights->size(), 2);
  EXPECT_NE(weights->idFromFingerprint(10), IndexedFloatFeature::kInvalidIndex);
  EXPECT_NE(weights->idFromFingerprint(20), IndexedFloatFeature::kInvalidIndex);
  EXPECT_EQ(weights->idFromFingerprint(30), IndexedFloatFeature::kInvalidIndex);
}

TEST(ConcurrentFeatureCollectorTest, ConcurrentCollectWithBoundedBundle) {
  ConcurrentFeatureCollector collector(FeatureIndexerHashFunction::FARMHASH32);

  constexpr int kNumFibers = 100;
  constexpr int kKeysPerFiber = 1000;
  // Overlapping key space to test cross-thread deduplication.
  constexpr int kMaxKey = 5000;

  {
    thread::BoundedBundle bundle(16);
    for (int i = 0; i < kNumFibers; ++i) {
      bundle.Add([&collector, i]() {
        for (int k = 0; k < kKeysPerFiber; ++k) {
          uint32_t fp = (i * 37 + k * 17) % kMaxKey;
          collector.idFromFingerprint(fp);
        }
      });
    }
    bundle.JoinAll();
  }

  EXPECT_GE(collector.ApproximateSize(), kMaxKey);

  ABSL_ASSERT_OK_AND_ASSIGN(auto weights,
                            std::move(collector).ToMutableFeatureWeights());

  EXPECT_EQ(weights->size(), kMaxKey);
  for (uint32_t fp = 0; fp < kMaxKey; ++fp) {
    EXPECT_NE(weights->idFromFingerprint(fp),
              IndexedFloatFeature::kInvalidIndex);
  }
}

TEST(ConcurrentFeatureCollectorTest,
     MultipleCollectorsSequentialOnSameThreads) {
  // Test that thread-local registrations reset across multiple collector
  // instances.
  for (int iter = 0; iter < 3; ++iter) {
    ConcurrentFeatureCollector collector(
        FeatureIndexerHashFunction::FARMHASH32);
    {
      thread::BoundedBundle bundle(8);
      for (int i = 0; i < 20; ++i) {
        bundle.Add([&collector, i, iter]() {
          collector.idFromFingerprint(i + iter * 100);
        });
      }
      bundle.JoinAll();
    }
    ABSL_ASSERT_OK_AND_ASSIGN(auto weights,
                              std::move(collector).ToMutableFeatureWeights());
    EXPECT_EQ(weights->size(), 20);
  }
}

TEST(ConcurrentFeatureCollectorTest, WarmupToSecondCollector) {
  ConcurrentFeatureCollector c1(FeatureIndexerHashFunction::FARMHASH32);
  c1.idFromFingerprint(1);
  c1.idFromFingerprint(2);

  ABSL_ASSERT_OK_AND_ASSIGN(auto fi, std::move(c1).ToMutableFeatureIndexer());
  EXPECT_EQ(fi->size(), 2);

  // Construct second collector from first.
  ConcurrentFeatureCollector c2(std::move(*fi));
  c2.idFromFingerprint(1);  // already in dic
  c2.idFromFingerprint(3);  // new

  ABSL_ASSERT_OK_AND_ASSIGN(auto weights,
                            std::move(c2).ToMutableFeatureWeights());
  EXPECT_EQ(weights->size(), 3);
  EXPECT_NE(weights->idFromFingerprint(1), IndexedFloatFeature::kInvalidIndex);
  EXPECT_NE(weights->idFromFingerprint(2), IndexedFloatFeature::kInvalidIndex);
  EXPECT_NE(weights->idFromFingerprint(3), IndexedFloatFeature::kInvalidIndex);
}

}  // namespace
}  // namespace subako_nlp
