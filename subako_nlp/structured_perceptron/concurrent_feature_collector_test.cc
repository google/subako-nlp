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
#include <vector>

#include "absl/status/status_matchers.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "gloop/thread/fiber/contrib/bounded_bundle/bounded_bundle.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/structured_perceptron/feature.h"
#include "subako_nlp/structured_perceptron/feature_indexer.h"
#include "subako_nlp/structured_perceptron/feature_indexer.lite.fbs.h"
#include "subako_nlp/structured_perceptron/feature_indexer_build.h"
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
  const auto id10 = weights->idFromFingerprint(10);
  const auto id20 = weights->idFromFingerprint(20);
  ASSERT_NE(id10, IndexedFloatFeature::kInvalidIndex);
  ASSERT_NE(id20, IndexedFloatFeature::kInvalidIndex);
  EXPECT_EQ(weights->idFromFingerprint(30), IndexedFloatFeature::kInvalidIndex);
  ASSERT_EQ(weights->feature_counts().size(), 2u);
  EXPECT_EQ(weights->feature_counts()[id10], 2u);
  EXPECT_EQ(weights->feature_counts()[id20], 1u);
}

TEST(ConcurrentFeatureCollectorTest, ZeroLookupsToMutableFeatureWeights) {
  {
    ConcurrentFeatureCollector empty_collector(
        FeatureIndexerHashFunction::FARMHASH32);
    ABSL_ASSERT_OK_AND_ASSIGN(
        auto weights, std::move(empty_collector).ToMutableFeatureWeights());
    EXPECT_EQ(weights->size(), 0u);
    EXPECT_TRUE(weights->feature_counts().empty());
  }
  {
    flatbuffers::FlatBufferBuilder seed_fbb;
    ABSL_ASSERT_OK_AND_ASSIGN(
        const auto seed_offset,
        BuildFeatureIndexerDataFromVectors(
            {10u, 20u}, FloatFeatureWeightVector{{1.0f, 2.0f}},
            FeatureIndexerHashFunction::XXHASH32, &seed_fbb));
    seed_fbb.Finish(seed_offset);
    ConcurrentFeatureCollector seeded_collector(
        flatbuffers::GetRoot<FeatureIndexerData>(seed_fbb.GetBufferPointer()));
    ABSL_ASSERT_OK_AND_ASSIGN(
        auto weights, std::move(seeded_collector).ToMutableFeatureWeights());
    EXPECT_EQ(weights->size(), 2u);
    ASSERT_EQ(weights->feature_counts().size(), 2u);
    EXPECT_EQ(weights->feature_counts()[0], 0u);
    EXPECT_EQ(weights->feature_counts()[1], 0u);
  }
}

TEST(ConcurrentFeatureCollectorTest, LoadRejectsDuplicateKeys) {
  flatbuffers::FlatBufferBuilder dup_fbb;
  ABSL_ASSERT_OK_AND_ASSIGN(
      const auto dup_offset,
      BuildFeatureIndexerDataFromVectors(
          {10u, 10u}, FloatFeatureWeightVector{{1.0f, 2.0f}},
          FeatureIndexerHashFunction::XXHASH32, &dup_fbb));
  dup_fbb.Finish(dup_offset);

  ConcurrentFeatureCollector collector(
      flatbuffers::GetRoot<FeatureIndexerData>(dup_fbb.GetBufferPointer()));
  EXPECT_FALSE(collector.status().ok());
  // Even if a caller mistakenly ignores status(), idFromFingerprint must not
  // dereference a null dic_counts_ against a non-empty dic_.
  EXPECT_EQ(collector.idFromFingerprint(10u), 0u);
  EXPECT_FALSE(std::move(collector).ToMutableFeatureWeights().ok());
}

TEST(ConcurrentFeatureCollectorTest, ConcurrentCollectWithBoundedBundle) {
  ConcurrentFeatureCollector collector(FeatureIndexerHashFunction::FARMHASH32);

  constexpr int kNumFibers = 100;
  constexpr int kKeysPerFiber = 1000;
  // Overlapping key space to test cross-thread deduplication and counting.
  constexpr int kMaxKey = 5000;
  std::vector<std::uint32_t> expected_counts(kMaxKey, 0);
  for (int i = 0; i < kNumFibers; ++i) {
    for (int k = 0; k < kKeysPerFiber; ++k) {
      ++expected_counts[(i * 37 + k * 17) % kMaxKey];
    }
  }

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
  ASSERT_EQ(weights->feature_counts().size(), kMaxKey);
  for (uint32_t fp = 0; fp < kMaxKey; ++fp) {
    const auto id = weights->idFromFingerprint(fp);
    ASSERT_NE(id, IndexedFloatFeature::kInvalidIndex);
    EXPECT_EQ(weights->feature_counts()[id], expected_counts[fp]);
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

  // Construct second collector from first (ToMutableFeatureIndexer discards
  // counts from c1).
  ConcurrentFeatureCollector c2(std::move(*fi));
  c2.idFromFingerprint(1);  // already in dic
  c2.idFromFingerprint(3);  // new

  ABSL_ASSERT_OK_AND_ASSIGN(auto weights,
                            std::move(c2).ToMutableFeatureWeights());
  EXPECT_EQ(weights->size(), 3);
  const auto id1 = weights->idFromFingerprint(1);
  const auto id2 = weights->idFromFingerprint(2);
  const auto id3 = weights->idFromFingerprint(3);
  ASSERT_NE(id1, IndexedFloatFeature::kInvalidIndex);
  ASSERT_NE(id2, IndexedFloatFeature::kInvalidIndex);
  ASSERT_NE(id3, IndexedFloatFeature::kInvalidIndex);
  ASSERT_EQ(weights->feature_counts().size(), 3u);
  EXPECT_EQ(weights->feature_counts()[id1], 1u);
  EXPECT_EQ(weights->feature_counts()[id2], 0u);
  EXPECT_EQ(weights->feature_counts()[id3], 1u);
}

TEST(ConcurrentFeatureCollectorTest, FlushPreservesWarmupAndEvictsDicCache) {
  // Warm up > 4096 distinct keys so subsequent parallel lookups evict slots
  // from each worker's 4096-slot dic_cache into the shared atomic dic_counts_.
  constexpr std::uint32_t kWarmupKeys = 5000;
  constexpr std::uint32_t kBatchedKeys = 100;
  constexpr int kNumFibers = 12;

  ConcurrentFeatureCollector collector(FeatureIndexerHashFunction::XXHASH32);
  for (std::uint32_t fp = 1; fp <= kWarmupKeys; ++fp) {
    collector.idFromFingerprint(fp);
    if (fp % 2 == 0) {
      collector.idFromFingerprint(fp);  // Warmup count = 2 for even fps.
    }
  }
  collector.Flush();

  // Parallel phase looks up fp <= kBatchedKeys twice before colliding keys
  // arrive (exercising batched slot.count > 1 eviction in dic_cache), hits all
  // warmed keys, and adds new keys > kWarmupKeys.
  {
    thread::BoundedBundle bundle(8);
    for (int f = 0; f < kNumFibers; ++f) {
      bundle.Add([&collector, f]() {
        for (std::uint32_t fp = 1; fp <= kWarmupKeys; ++fp) {
          collector.idFromFingerprint(fp);
          if (fp <= kBatchedKeys) {
            collector.idFromFingerprint(fp);
          }
        }
        collector.idFromFingerprint(kWarmupKeys + 1);
        collector.idFromFingerprint(kWarmupKeys + 100 + f);
      });
    }
    bundle.JoinAll();
  }

  ABSL_ASSERT_OK_AND_ASSIGN(auto weights,
                            std::move(collector).ToMutableFeatureWeights());
  ASSERT_EQ(weights->size(), kWarmupKeys + 1 + kNumFibers);
  ASSERT_EQ(weights->feature_counts().size(), weights->size());

  for (std::uint32_t fp = 1; fp <= kWarmupKeys; ++fp) {
    const auto id = weights->idFromFingerprint(fp);
    ASSERT_NE(id, IndexedFloatFeature::kInvalidIndex);
    const std::uint32_t per_fiber = fp <= kBatchedKeys ? 2u : 1u;
    const std::uint32_t expected =
        (fp % 2 == 0 ? 2u : 1u) + per_fiber * kNumFibers;
    EXPECT_EQ(weights->feature_counts()[id], expected);
  }
  const auto shared_new_id = weights->idFromFingerprint(kWarmupKeys + 1);
  ASSERT_NE(shared_new_id, IndexedFloatFeature::kInvalidIndex);
  EXPECT_EQ(weights->feature_counts()[shared_new_id],
            static_cast<std::uint32_t>(kNumFibers));
  for (int f = 0; f < kNumFibers; ++f) {
    const auto per_fiber_id = weights->idFromFingerprint(kWarmupKeys + 100 + f);
    ASSERT_NE(per_fiber_id, IndexedFloatFeature::kInvalidIndex);
    EXPECT_EQ(weights->feature_counts()[per_fiber_id], 1u);
  }
}

TEST(ConcurrentFeatureCollectorTest, SetCountFrequenciesFalseSkipsCounting) {
  ConcurrentFeatureCollector collector(FeatureIndexerHashFunction::XXHASH32);
  collector.idFromFingerprint(10u);
  collector.idFromFingerprint(10u);
  collector.Flush();

  // Populate live entries in both ws.dic_cache (10u) and ws.counts (15u), then
  // toggle set_count_frequencies(false) WITHOUT an intervening Flush().
  collector.idFromFingerprint(10u);
  collector.idFromFingerprint(15u);

  collector.set_count_frequencies(false);
  collector.idFromFingerprint(10u);  // dic_ hit: must not increment dic_cache.
  collector.idFromFingerprint(15u);  // ws.counts hit: must not increment.
  collector.idFromFingerprint(20u);  // unseen: registered with count 0.
  collector.idFromFingerprint(20u);

  // Re-enable counting for another phase.
  collector.Flush();
  collector.set_count_frequencies(true);
  collector.idFromFingerprint(10u);
  collector.idFromFingerprint(30u);

  ABSL_ASSERT_OK_AND_ASSIGN(auto weights,
                            std::move(collector).ToMutableFeatureWeights());
  ASSERT_EQ(weights->size(), 4u);
  const auto id10 = weights->idFromFingerprint(10u);
  const auto id15 = weights->idFromFingerprint(15u);
  const auto id20 = weights->idFromFingerprint(20u);
  const auto id30 = weights->idFromFingerprint(30u);
  ASSERT_NE(id10, IndexedFloatFeature::kInvalidIndex);
  ASSERT_NE(id15, IndexedFloatFeature::kInvalidIndex);
  ASSERT_NE(id20, IndexedFloatFeature::kInvalidIndex);
  ASSERT_NE(id30, IndexedFloatFeature::kInvalidIndex);
  EXPECT_EQ(weights->feature_counts()[id10], 4u);
  EXPECT_EQ(weights->feature_counts()[id15], 1u);
  EXPECT_EQ(weights->feature_counts()[id20], 0u);
  EXPECT_EQ(weights->feature_counts()[id30], 1u);
}

TEST(ConcurrentFeatureCollectorTest, ConcurrentCountsAcrossDicAndNewFeatures) {
  // Seed initial dic_ from serialized FeatureIndexerData (keys 10 and 20).
  flatbuffers::FlatBufferBuilder seed_fbb;
  ABSL_ASSERT_OK_AND_ASSIGN(
      const auto seed_offset,
      BuildFeatureIndexerDataFromVectors(
          {10u, 20u}, FloatFeatureWeightVector{{1.0f, 2.0f}},
          FeatureIndexerHashFunction::XXHASH32, &seed_fbb));
  seed_fbb.Finish(seed_offset);
  const auto* seed_data =
      flatbuffers::GetRoot<FeatureIndexerData>(seed_fbb.GetBufferPointer());

  ConcurrentFeatureCollector collector(seed_data);
  ABSL_ASSERT_OK(collector.status());

  constexpr int kNumFibers = 16;
  constexpr int kRepeatsPerFiber = 25;
  {
    thread::BoundedBundle bundle(8);
    for (int i = 0; i < kNumFibers; ++i) {
      bundle.Add([&collector]() {
        for (int r = 0; r < kRepeatsPerFiber; ++r) {
          collector.idFromFingerprint(10u);  // Pre-existing in dic_ (2x).
          collector.idFromFingerprint(10u);
          collector.idFromFingerprint(30u);  // New feature (3x).
          collector.idFromFingerprint(30u);
          collector.idFromFingerprint(30u);
          collector.idFromFingerprint(40u);  // New feature (1x).
        }
      });
    }
    bundle.JoinAll();
  }

  ABSL_ASSERT_OK_AND_ASSIGN(auto weights,
                            std::move(collector).ToMutableFeatureWeights());
  ASSERT_EQ(weights->size(), 4u);
  ASSERT_EQ(weights->feature_counts().size(), 4u);

  const auto id10 = weights->idFromFingerprint(10u);
  const auto id20 = weights->idFromFingerprint(20u);
  const auto id30 = weights->idFromFingerprint(30u);
  const auto id40 = weights->idFromFingerprint(40u);
  ASSERT_NE(id10, IndexedFloatFeature::kInvalidIndex);
  ASSERT_NE(id20, IndexedFloatFeature::kInvalidIndex);
  ASSERT_NE(id30, IndexedFloatFeature::kInvalidIndex);
  ASSERT_NE(id40, IndexedFloatFeature::kInvalidIndex);
  EXPECT_EQ(weights->feature_counts()[id10],
            static_cast<std::uint32_t>(kNumFibers * kRepeatsPerFiber * 2));
  EXPECT_EQ(weights->feature_counts()[id20], 0u);
  EXPECT_EQ(weights->feature_counts()[id30],
            static_cast<std::uint32_t>(kNumFibers * kRepeatsPerFiber * 3));
  EXPECT_EQ(weights->feature_counts()[id40],
            static_cast<std::uint32_t>(kNumFibers * kRepeatsPerFiber));

  // Leave fp=30 at weight 0.0 (dropped on Save) and set fp=10 to non-zero.
  // Saving with a single-bucket cache (2 slots) must cache fp=30 as
  // kInvalidIndex in slot 0 and fp=10 as a hit in slot 1.
  (*weights->mutable_weight_vector())[id10] = 3.5f;
  (*weights->mutable_weight_vector())[id30] = 0.0f;
  (*weights->mutable_weight_vector())[id40] = -1.0f;
  flatbuffers::FlatBufferBuilder saved_fbb;
  ABSL_ASSERT_OK_AND_ASSIGN(
      const auto saved_offset,
      weights->Save(&saved_fbb, FeatureLookupCacheOptions{.max_entries = 2}));
  saved_fbb.Finish(saved_offset);
  const auto* saved_data =
      flatbuffers::GetRoot<FeatureIndexerData>(saved_fbb.GetBufferPointer());
  ASSERT_NE(saved_data->lookup_cache(), nullptr);
  ASSERT_EQ(saved_data->lookup_cache()->entries()->size(), 2u);
  EXPECT_EQ(saved_data->lookup_cache()->entries()->Get(0)->fingerprint(), 30u);
  EXPECT_EQ(saved_data->lookup_cache()->entries()->Get(0)->id(),
            IndexedFloatFeature::kInvalidIndex);
  EXPECT_EQ(saved_data->lookup_cache()->entries()->Get(1)->fingerprint(), 10u);
  EXPECT_EQ(saved_data->lookup_cache()->entries()->Get(1)->id(), 0u);

  const auto fi = FeatureIndexer::New(saved_data);
  ABSL_ASSERT_OK(fi->status());
  EXPECT_EQ(fi->idFromFingerprint(10u), 0u);
  EXPECT_EQ(fi->idFromFingerprint(20u), 1u);
  EXPECT_EQ(fi->idFromFingerprint(30u), IndexedFloatFeature::kInvalidIndex);
  EXPECT_EQ(fi->idFromFingerprint(40u), 2u);
}

}  // namespace
}  // namespace subako_nlp
