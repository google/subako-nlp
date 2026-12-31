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

#include "subako_nlp/structured_perceptron/feature_indexer.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "flatbuffers/vector.h"
#include "gloop/util/coding/elias_fano/coding.h"
#include "gloop/util/coding/elias_fano/options.h"
#include "gloop/util/task/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "protobuf-matchers/protocol-buffer-matchers.h"
#include "subako_nlp/structured_perceptron/feature.h"
#include "subako_nlp/structured_perceptron/feature_indexer.lite.fbs.h"
#include "subako_nlp/structured_perceptron/feature_indexer_build.h"
#include "subako_nlp/structured_perceptron/mutable_feature_indexer.h"

#define EXPECT_NOT_OK(expression) \
  EXPECT_THAT(expression, ::testing::Not(::absl_testing::IsOk()))

namespace subako_nlp {
namespace {

void MakeTestFeatureIndexer(absl::btree_map<std::string, float>* expected,
                            const MutableFeatureIndexer& feature_indexer) {
  auto* w = feature_indexer.mutable_weight_vector();
  for (int i = 0; i < 500; ++i) {
    const std::string key = absl::StrCat("key", i % 500);
    const float v = static_cast<float>(i % 100);
    const int id = feature_indexer.id(key);
    CHECK_NE(-1, id);
    (*expected)[key] = v;
    (*w)[id] = v;
  }
}
}  // namespace

TEST(FeatureIndexerTest, BasicTest) {
  flatbuffers::FlatBufferBuilder fbb;
  const FeatureIndexerData* fi_data = nullptr;
  absl::btree_map<std::string, float> expected;

  {
    const MutableFeatureIndexer feature_indexer{
        FeatureIndexerHashFunction::XXHASH32};
    ABSL_EXPECT_OK(feature_indexer.status());
    EXPECT_EQ(0, feature_indexer.size());
    EXPECT_TRUE(feature_indexer.mutable_weight_vector()->empty());
    MakeTestFeatureIndexer(&expected, feature_indexer);
    EXPECT_EQ(500, feature_indexer.size());
    ABSL_ASSERT_OK_AND_ASSIGN(const auto data_offset,
                              feature_indexer.Save(fbb));
    fbb.Finish(data_offset);
    fi_data = flatbuffers::GetRoot<FeatureIndexerData>(fbb.GetBufferPointer());
  }

  {
    // feature_indexer_proto must be passed for immutable mode.
    const auto fi = FeatureIndexer::New(nullptr);
    EXPECT_NOT_OK(fi->status());
  }

  // Immutable mode.
  {
    const auto immutable_feature_indexer = FeatureIndexer::New(fi_data);
    ABSL_EXPECT_OK(immutable_feature_indexer->status());
    // feature with zero weight are ignored.
    EXPECT_EQ(500 - 5, immutable_feature_indexer->size());
    for (const auto& [key, expected_weight] : expected) {
      const int id = immutable_feature_indexer->id(key);
      if (id == -1) {
        EXPECT_EQ(0.0, expected_weight);
      } else {
        EXPECT_EQ(immutable_feature_indexer->GetWeight(id), expected_weight);
      }
    }
  }

  // Mutable mode.
  {
    const MutableFeatureIndexer mutable_feature_indexer(fi_data);
    ABSL_ASSERT_OK(mutable_feature_indexer.status());
    EXPECT_EQ(500 - 5, mutable_feature_indexer.size());
    auto* w = mutable_feature_indexer.mutable_weight_vector();
    for (const auto& it : expected) {
      const int id = mutable_feature_indexer.id(it.first);
      EXPECT_NE(-1, id);
      EXPECT_EQ((*w)[id], it.second);
    }
    EXPECT_EQ(500, mutable_feature_indexer.size());
  }
}

TEST(FeatureIndexerTest, Invalid_NumKeysNeqNumWeights) {
  flatbuffers::FlatBufferBuilder fbb;
  const auto fb_keys = BuildFeatureKeysData(
      std::vector<IndexedFloatFeature::IndexType>{{1, 2}}, fbb);
  const auto fb_weights =
      CreateFeatureWeightsFloats(fbb, fbb.CreateVector(std::vector<float>{1.0}))
          .Union();
  const auto data_offset = CreateFeatureIndexerData(
      fbb, fb_keys, FeatureWeightsData::FeatureWeightsFloats, fb_weights,
      FeatureIndexerHashFunction::XXHASH32);
  const auto feature_indexer = FeatureIndexer::New(
      flatbuffers::GetTemporaryPointer<FeatureIndexerData>(fbb, data_offset));
  EXPECT_NOT_OK(feature_indexer->status());
}

TEST(FeatureIndexersArrayTest, Basic) {
  flatbuffers::FlatBufferBuilder fbb;
  const auto fb_keys1 = BuildFeatureKeysData(
      std::vector<IndexedFloatFeature::IndexType>{{1, 2}}, fbb);
  const auto fb_weights1 =
      CreateFeatureWeightsFloats(fbb,
                                 fbb.CreateVector(std::vector<float>{1.0, 2.0}))
          .Union();

  const auto fb_keys2 = BuildFeatureKeysData(
      std::vector<IndexedFloatFeature::IndexType>{{3, 4}}, fbb);
  const auto fb_weights2 =
      CreateFeatureWeightsFloats(fbb,
                                 fbb.CreateVector(std::vector<float>{3.0, 4.0}))
          .Union();

  const FeatureIndexerData* const data[2]{
      flatbuffers::GetTemporaryPointer<FeatureIndexerData>(
          fbb, CreateFeatureIndexerData(
                   fbb, fb_keys1, FeatureWeightsData::FeatureWeightsFloats,
                   fb_weights1, FeatureIndexerHashFunction::XXHASH32)),
      flatbuffers::GetTemporaryPointer<FeatureIndexerData>(
          fbb, CreateFeatureIndexerData(
                   fbb, fb_keys2, FeatureWeightsData::FeatureWeightsFloats,
                   fb_weights2, FeatureIndexerHashFunction::XXHASH32))};

  ABSL_ASSERT_OK_AND_ASSIGN(
      const auto indexers_ptr,
      FeatureIndexersArray::Make(2, [&](std::size_t i) { return data[i]; }));
  const auto& indexers = *indexers_ptr;
  EXPECT_EQ(indexers[0].GetWeight(0), 1.0);
  EXPECT_EQ(indexers[0].GetWeight(1), 2.0);
  EXPECT_EQ(indexers[1].GetWeight(0), 3.0);
  EXPECT_EQ(indexers[1].GetWeight(1), 4.0);
}

bool MixAndCheck(Fingerprint32Mixer& mixer,
                 absl::btree_set<std::uint32_t>& fingerprints,
                 std::uint32_t constituent_fingerprint) {
  mixer.Add(constituent_fingerprint);
  std::uint32_t value = mixer.Value();
  // Multiple calls to Value() without adding fingerprints is idempotent and no
  // fingerprint is repeated.
  const bool result =
      value == mixer.Value() && fingerprints.find(value) == fingerprints.end();
  fingerprints.insert(value);
  return result;
}

class Fingerprint32MixerTest
    : public ::testing::TestWithParam<FeatureIndexerHashFunction> {};

TEST_P(Fingerprint32MixerTest, Basic) {
  // We collect all fingerprints produced by the mixer and check that different
  // sequences of constituent fingerprints yield different overall fingerprints.
  Fingerprint32Mixer mixer{GetParam()};
  absl::btree_set<std::uint32_t> fingerprints;

  // Fingerprint of the empty sequence.
  fingerprints.insert(mixer.Value());

  // [0, 127] added 3 times (having the same value multiple times should produce
  // different fingerprints).
  for (std::uint32_t i = 0; i < 128; ++i) {
    EXPECT_TRUE(MixAndCheck(mixer, fingerprints, i));
  }
  for (std::uint32_t i = 0; i < 128; ++i) {
    EXPECT_TRUE(MixAndCheck(mixer, fingerprints, i));
  }
  for (std::uint32_t i = 0; i < 128; ++i) {
    EXPECT_TRUE(MixAndCheck(mixer, fingerprints, i));
  }

  // A single bit set.
  for (std::uint32_t i = 0; i < 31; ++i) {
    EXPECT_TRUE(MixAndCheck(mixer, fingerprints, 1 << i));
  }
  // A block of bits set.
  for (std::uint32_t i = 0; i < 31; ++i) {
    EXPECT_TRUE(MixAndCheck(mixer, fingerprints, (1 << i) - 1));
  }

  // All fingerprints produced so far.
  absl::btree_set<std::uint32_t> fingerprints_so_far = fingerprints;
  for (auto fingerprint : fingerprints_so_far) {
    EXPECT_TRUE(MixAndCheck(mixer, fingerprints, fingerprint));
  }
}

INSTANTIATE_TEST_SUITE_P(
    HashFunction, Fingerprint32MixerTest,
    testing::Values(FeatureIndexerHashFunction::FARMHASH32,
                    FeatureIndexerHashFunction::XXHASH32,
                    FeatureIndexerHashFunction::XXHASH3_32));

namespace {

// Helper to build a FeatureIndexerData with an optional static lookup cache
// from (keys, weights) and a map of lookup counts (including absent keys).
absl::StatusOr<flatbuffers::Offset<FeatureIndexerData>>
BuildCachedIndexerDataForTest(
    const std::vector<std::uint32_t>& keys,
    const FloatFeatureWeightVector& weights,
    const absl::flat_hash_map<std::uint32_t, std::uint32_t>& counts,
    const FeatureLookupCacheOptions& options,
    flatbuffers::FlatBufferBuilder& fbb) {
  absl::flat_hash_map<std::uint32_t, IndexedFloatFeature::IndexType> dic;
  std::vector<std::uint32_t> feature_counts;
  dic.reserve(counts.size());
  feature_counts.reserve(counts.size());
  for (const auto& [fp, count] : counts) {
    const auto id = static_cast<IndexedFloatFeature::IndexType>(dic.size());
    dic.emplace(fp, id);
    feature_counts.push_back(count);
  }
  flatbuffers::Offset<FeatureLookupCache> fb_cache;
  if (options.max_entries > 0) {
    ABSL_ASSIGN_OR_RETURN(
        fb_cache,
        BuildFeatureLookupCache(dic, feature_counts, keys, options, fbb));
  }
  return BuildFeatureIndexerDataFromVectors(
      keys, weights, FeatureIndexerHashFunction::XXHASH32, fbb, fb_cache);
}

// Helper to build a FeatureIndexerData with explicit raw cache entries for
// sentinel and validation tests.
const FeatureIndexerData* BuildRawCachedIndexerData(
    const std::vector<std::uint32_t>& keys, const std::vector<float>& weights,
    bool include_entries, const std::vector<FeatureLookupCacheEntry>& entries,
    std::uint32_t hash_multiplier, flatbuffers::FlatBufferBuilder& fbb) {
  const auto fb_keys = BuildFeatureKeysData(keys, fbb);
  const auto fb_weights =
      CreateFeatureWeightsFloats(fbb, fbb.CreateVector(weights)).Union();
  flatbuffers::Offset<flatbuffers::Vector<const FeatureLookupCacheEntry*>>
      fb_entries;
  if (include_entries) {
    fbb.ForceVectorAlignment(entries.size(), sizeof(FeatureLookupCacheEntry),
                             16);
    fb_entries = fbb.CreateVectorOfStructs(entries);
  }
  const auto fb_cache =
      CreateFeatureLookupCache(fbb, fb_entries, hash_multiplier);
  fbb.Finish(CreateFeatureIndexerData(
      fbb, fb_keys, FeatureWeightsData::FeatureWeightsFloats, fb_weights,
      FeatureIndexerHashFunction::XXHASH32, fb_cache));
  return flatbuffers::GetRoot<FeatureIndexerData>(fbb.GetBufferPointer());
}

}  // namespace

TEST(FeatureIndexerLookupCacheTest, LookupAcrossSizesAndEdgeCases) {
  // Include fingerprint 0 as a real feature key to verify it bypasses the
  // cache and falls through to Elias-Fano.
  const std::vector<std::uint32_t> keys{0, 10, 20, 30, 40, 50, 1000, 999999};
  const FloatFeatureWeightVector weights{
      {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f}};

  flatbuffers::FlatBufferBuilder base_fbb;
  ABSL_ASSERT_OK_AND_ASSIGN(
      const auto base_offset,
      BuildFeatureIndexerDataFromVectors(
          keys, weights, FeatureIndexerHashFunction::XXHASH32, base_fbb));
  base_fbb.Finish(base_offset);
  const auto* base_data =
      flatbuffers::GetRoot<FeatureIndexerData>(base_fbb.GetBufferPointer());
  const auto uncached = FeatureIndexer::New(base_data);
  ABSL_ASSERT_OK(uncached->status());
  EXPECT_EQ(uncached->lookup_cache_size(), 0u);
  EXPECT_FALSE(absl::StrContains(uncached->SizeDebugString(), "cache="));

  const absl::flat_hash_map<std::uint32_t, std::uint32_t> counts{
      {0, 1000},     // Must never be cached.
      {10, 50},      // Present.
      {20, 40},      // Present.
      {30, 30},      // Present.
      {1000, 20},    // Present.
      {77, 100},     // Absent hot miss.
      {88, 90},      // Absent hot miss.
      {999998, 10},  // Absent.
  };

  for (const std::size_t max_entries :
       {std::size_t{2}, std::size_t{8}, std::size_t{32}}) {
    flatbuffers::FlatBufferBuilder cached_fbb;
    FeatureLookupCacheOptions options;
    options.max_entries = max_entries;
    ABSL_ASSERT_OK_AND_ASSIGN(const auto cached_offset,
                              BuildCachedIndexerDataForTest(
                                  keys, weights, counts, options, cached_fbb));
    cached_fbb.Finish(cached_offset);
    const auto* cached_data =
        flatbuffers::GetRoot<FeatureIndexerData>(cached_fbb.GetBufferPointer());

    const auto cached = FeatureIndexer::New(cached_data);
    ABSL_ASSERT_OK(cached->status());
    EXPECT_EQ(cached->lookup_cache_size(), max_entries);
    EXPECT_TRUE(absl::StrContains(cached->SizeDebugString(), "cache="));

    for (std::size_t i = 0; i < keys.size(); ++i) {
      EXPECT_EQ(cached->idFromFingerprint(keys[i]), i);
      EXPECT_FLOAT_EQ(cached->GetWeight(i), weights[i]);
    }
    for (const std::uint32_t absent_fp : {1u, 15u, 77u, 88u, 999998u}) {
      EXPECT_EQ(cached->idFromFingerprint(absent_fp),
                IndexedFloatFeature::kInvalidIndex);
    }
  }
}

TEST(FeatureIndexerLookupCacheTest, FingerprintZeroAbsentFallsThrough) {
  const std::vector<std::uint32_t> keys{10, 20, 30};
  const FloatFeatureWeightVector weights{{1.0f, 2.0f, 3.0f}};

  // A cache with empty (0, 0) slots must still fall through on lookup(0) and
  // return kInvalidIndex instead of matching an empty slot.
  flatbuffers::FlatBufferBuilder cached_fbb;
  FeatureLookupCacheOptions options;
  options.max_entries = 8;
  ABSL_ASSERT_OK_AND_ASSIGN(
      const auto cached_offset,
      BuildCachedIndexerDataForTest(keys, weights, {{10u, 5}}, options,
                                    cached_fbb));
  cached_fbb.Finish(cached_offset);
  const auto cached = FeatureIndexer::New(
      flatbuffers::GetRoot<FeatureIndexerData>(cached_fbb.GetBufferPointer()));
  ABSL_ASSERT_OK(cached->status());
  EXPECT_EQ(cached->idFromFingerprint(0), IndexedFloatFeature::kInvalidIndex);
  EXPECT_EQ(cached->idFromFingerprint(10), 0u);
}

TEST(FeatureIndexerLookupCacheTest, ServesDirectlyFromCacheForNonZeroFp) {
  // Single 2-way bucket (num_buckets == 1) with valid in-range sentinel IDs
  // for absent fingerprints so a match proves the cache served the answer
  // instead of Elias-Fano (which would return kInvalidIndex).
  flatbuffers::FlatBufferBuilder fbb;
  const auto* data = BuildRawCachedIndexerData(
      {10, 20}, {1.0f, 2.0f}, /*include_entries=*/true,
      {FeatureLookupCacheEntry(888, 1), FeatureLookupCacheEntry(999, 0)},
      kDefaultLookupCacheHashMultiplier, fbb);

  const auto fi = FeatureIndexer::New(data);
  ABSL_ASSERT_OK(fi->status());
  EXPECT_EQ(fi->idFromFingerprint(888), 1u);
  EXPECT_EQ(fi->idFromFingerprint(999), 0u);
  EXPECT_EQ(fi->idFromFingerprint(0), IndexedFloatFeature::kInvalidIndex);
  EXPECT_EQ(fi->idFromFingerprint(10), 0u);
}

TEST(FeatureIndexerLookupCacheTest, MultiBucketSentinelSelection) {
  // 4 buckets (8 entries), shift = 30, hash_multiplier = 1 so bucket index is
  // the top 2 bits of fp: fp_b = (b << 30) | low_bits.
  // Include kFpB3S0 in `keys` (index 4) so returning kInvalidIndex proves
  // bucket 3 hit the cache rather than falling through to Elias-Fano.
  constexpr std::uint32_t kFpB0S0 = (0u << 30) | 111u;
  constexpr std::uint32_t kFpB0S1 = (0u << 30) | 222u;
  constexpr std::uint32_t kFpB1S0 = (1u << 30) | 333u;
  constexpr std::uint32_t kFpB2S1 = (2u << 30) | 444u;
  constexpr std::uint32_t kFpB3S0 = (3u << 30) | 555u;

  std::vector<FeatureLookupCacheEntry> entries(8,
                                               FeatureLookupCacheEntry(0, 0));
  entries[0] = FeatureLookupCacheEntry(kFpB0S0, 3);
  entries[1] = FeatureLookupCacheEntry(kFpB0S1, 2);
  entries[2] = FeatureLookupCacheEntry(kFpB1S0, 1);
  entries[5] = FeatureLookupCacheEntry(kFpB2S1, 0);
  entries[6] =
      FeatureLookupCacheEntry(kFpB3S0, IndexedFloatFeature::kInvalidIndex);

  flatbuffers::FlatBufferBuilder fbb;
  const auto* data = BuildRawCachedIndexerData(
      {10, 20, 30, 40, kFpB3S0}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f},
      /*include_entries=*/true, entries, /*hash_multiplier=*/1u, fbb);

  const auto fi = FeatureIndexer::New(data);
  ABSL_ASSERT_OK(fi->status());
  EXPECT_EQ(fi->lookup_cache_size(), 8u);
  EXPECT_EQ(fi->idFromFingerprint(kFpB0S0), 3u);
  EXPECT_EQ(fi->idFromFingerprint(kFpB0S1), 2u);
  EXPECT_EQ(fi->idFromFingerprint(kFpB1S0), 1u);
  EXPECT_EQ(fi->idFromFingerprint(kFpB2S1), 0u);
  EXPECT_EQ(fi->idFromFingerprint(kFpB3S0), IndexedFloatFeature::kInvalidIndex);
  // Keys in Elias-Fano that miss the cache still resolve accurately.
  EXPECT_EQ(fi->idFromFingerprint(10u), 0u);
  EXPECT_EQ(fi->idFromFingerprint(40u), 3u);
  EXPECT_EQ(fi->idFromFingerprint(0u), IndexedFloatFeature::kInvalidIndex);
}

TEST(FeatureIndexerLookupCacheTest, EmptyFeatureIndexerWithCache) {
  const std::vector<std::uint32_t> keys;
  const FloatFeatureWeightVector weights;

  flatbuffers::FlatBufferBuilder cached_fbb;
  FeatureLookupCacheOptions options;
  options.max_entries = 4;
  ABSL_ASSERT_OK_AND_ASSIGN(
      const auto cached_offset,
      BuildCachedIndexerDataForTest(keys, weights, {{123u, 5}, {456u, 3}},
                                    options, cached_fbb));
  cached_fbb.Finish(cached_offset);
  const auto cached = FeatureIndexer::New(
      flatbuffers::GetRoot<FeatureIndexerData>(cached_fbb.GetBufferPointer()));
  ABSL_ASSERT_OK(cached->status());
  EXPECT_EQ(cached->size(), 0u);
  EXPECT_EQ(cached->lookup_cache_size(), 4u);
  EXPECT_EQ(cached->idFromFingerprint(0), IndexedFloatFeature::kInvalidIndex);
  EXPECT_EQ(cached->idFromFingerprint(123), IndexedFloatFeature::kInvalidIndex);
  EXPECT_EQ(cached->idFromFingerprint(789), IndexedFloatFeature::kInvalidIndex);
}

TEST(FeatureIndexerLookupCacheTest, SizeDebugStringIncludesCacheBytes) {
  const std::vector<std::uint32_t> keys{1, 2, 3, 4};
  const FloatFeatureWeightVector weights{{1.0f, 2.0f, 3.0f, 4.0f}};
  flatbuffers::FlatBufferBuilder base_fbb;
  ABSL_ASSERT_OK_AND_ASSIGN(
      const auto base_offset,
      BuildFeatureIndexerDataFromVectors(
          keys, weights, FeatureIndexerHashFunction::XXHASH32, base_fbb));
  base_fbb.Finish(base_offset);
  const auto uncached = FeatureIndexer::New(
      flatbuffers::GetRoot<FeatureIndexerData>(base_fbb.GetBufferPointer()));
  ABSL_ASSERT_OK(uncached->status());

  flatbuffers::FlatBufferBuilder cached_fbb;
  FeatureLookupCacheOptions options;
  options.max_entries = 131072;  // 131072 * 8 bytes = 1 MiB.
  ABSL_ASSERT_OK_AND_ASSIGN(
      const auto cached_offset,
      BuildCachedIndexerDataForTest(keys, weights, {{1u, 10}}, options,
                                    cached_fbb));
  cached_fbb.Finish(cached_offset);
  const auto cached = FeatureIndexer::New(
      flatbuffers::GetRoot<FeatureIndexerData>(cached_fbb.GetBufferPointer()));
  ABSL_ASSERT_OK(cached->status());

  const std::string uncached_str = uncached->SizeDebugString();
  const std::string cached_str = cached->SizeDebugString();
  EXPECT_FALSE(absl::StrContains(uncached_str, "cache="));
  EXPECT_TRUE(absl::StrContains(cached_str, "cache=1M "));
  EXPECT_NE(uncached_str, cached_str);

  // Non-OK FeatureIndexer must not crash in SizeDebugString or
  // lookup_cache_size.
  const auto invalid = FeatureIndexer::New(nullptr);
  EXPECT_NOT_OK(invalid->status());
  EXPECT_EQ(invalid->lookup_cache_size(), 0u);
  EXPECT_TRUE(absl::StrContains(invalid->SizeDebugString(), "error:"));
}

TEST(FeatureIndexerLookupCacheTest, InvalidCacheRejectedByLoad) {
  auto make_with_entries =
      [](const std::vector<std::uint32_t>& keys,
         const std::vector<float>& weights, bool include_entries,
         const std::vector<FeatureLookupCacheEntry>& entries,
         std::uint32_t hash_multiplier) {
        flatbuffers::FlatBufferBuilder fbb;
        const auto* data = BuildRawCachedIndexerData(
            keys, weights, include_entries, entries, hash_multiplier, fbb);
        return FeatureIndexer::New(data)->status();
      };

  const std::vector<std::uint32_t> keys{1, 2};
  const std::vector<float> weights{1.0f, 2.0f};

  // Missing entries vector.
  EXPECT_NOT_OK(make_with_entries(keys, weights, /*include_entries=*/false, {},
                                  kDefaultLookupCacheHashMultiplier));
  // Empty entries vector.
  EXPECT_NOT_OK(make_with_entries(keys, weights, /*include_entries=*/true, {},
                                  kDefaultLookupCacheHashMultiplier));
  // hash_multiplier == 0.
  EXPECT_NOT_OK(make_with_entries(
      keys, weights, /*include_entries=*/true,
      std::vector<FeatureLookupCacheEntry>(4, FeatureLookupCacheEntry(0, 0)),
      0));
  // Odd number of entries (not a multiple of 2).
  EXPECT_NOT_OK(make_with_entries(
      keys, weights, /*include_entries=*/true,
      std::vector<FeatureLookupCacheEntry>(5, FeatureLookupCacheEntry(0, 0)),
      kDefaultLookupCacheHashMultiplier));
  // num_buckets (3) not a power of two.
  EXPECT_NOT_OK(make_with_entries(
      keys, weights, /*include_entries=*/true,
      std::vector<FeatureLookupCacheEntry>(6, FeatureLookupCacheEntry(0, 0)),
      kDefaultLookupCacheHashMultiplier));
  // Out-of-range entry.id() (>= num_keys and != kInvalidIndex).
  EXPECT_NOT_OK(make_with_entries(
      keys, weights, /*include_entries=*/true,
      {FeatureLookupCacheEntry(99, 2), FeatureLookupCacheEntry(0, 0)},
      kDefaultLookupCacheHashMultiplier));
  // Empty indexer (num_keys == 0) with non-kInvalidIndex cached id.
  EXPECT_NOT_OK(make_with_entries(
      {}, {}, /*include_entries=*/true,
      {FeatureLookupCacheEntry(99, 0), FeatureLookupCacheEntry(0, 0)},
      kDefaultLookupCacheHashMultiplier));
  // Empty slot sentinel violation (fp == 0 with id != 0).
  EXPECT_NOT_OK(make_with_entries(
      keys, weights, /*include_entries=*/true,
      {FeatureLookupCacheEntry(0, 1), FeatureLookupCacheEntry(0, 0)},
      kDefaultLookupCacheHashMultiplier));
}

TEST(FeatureIndexersArrayTest, MixedCachedAndUncached) {
  flatbuffers::FlatBufferBuilder fbb0;
  ABSL_ASSERT_OK_AND_ASSIGN(const auto off0,
                            BuildFeatureIndexerDataFromVectors(
                                {1, 2}, FloatFeatureWeightVector{{1.0f, 2.0f}},
                                FeatureIndexerHashFunction::XXHASH32, fbb0));
  fbb0.Finish(off0);
  const auto* data0 =
      flatbuffers::GetRoot<FeatureIndexerData>(fbb0.GetBufferPointer());

  // Element 1: 8-entry cache built via BuildFeatureLookupCache.
  flatbuffers::FlatBufferBuilder fbb1;
  FeatureLookupCacheOptions opt1;
  opt1.max_entries = 8;
  ABSL_ASSERT_OK_AND_ASSIGN(
      const auto off1,
      BuildCachedIndexerDataForTest(
          {0, 10, 20}, FloatFeatureWeightVector{{0.5f, 10.0f, 20.0f}},
          {{10u, 5}, {99u, 4}}, opt1, fbb1));
  fbb1.Finish(off1);
  const auto* data1 =
      flatbuffers::GetRoot<FeatureIndexerData>(fbb1.GetBufferPointer());

  // Element 2: 2-entry single-bucket cache with an in-range sentinel id on an
  // absent fp (777 -> 1) to prove cached dispatch is actually used.
  flatbuffers::FlatBufferBuilder fbb2;
  const auto* data2 = BuildRawCachedIndexerData(
      {10, 20}, {10.0f, 20.0f}, /*include_entries=*/true,
      {FeatureLookupCacheEntry(777, 1), FeatureLookupCacheEntry(0, 0)},
      kDefaultLookupCacheHashMultiplier, fbb2);

  // Verify all-uncached array path.
  const FeatureIndexerData* const uncached_items[2] = {data0, data0};
  ABSL_ASSERT_OK_AND_ASSIGN(const auto uncached_array,
                            FeatureIndexersArray::Make(2, [&](std::size_t i) {
                              return uncached_items[i];
                            }));
  EXPECT_EQ((*uncached_array)[0].lookup_cache_size(), 0u);
  EXPECT_EQ((*uncached_array)[1].idFromFingerprint(2), 1u);

  // Verify mixed cached/uncached array path.
  const FeatureIndexerData* const items[3] = {data0, data1, data2};
  ABSL_ASSERT_OK_AND_ASSIGN(
      const auto array,
      FeatureIndexersArray::Make(3, [&](std::size_t i) { return items[i]; }));

  EXPECT_EQ((*array)[0].lookup_cache_size(), 0u);
  EXPECT_EQ((*array)[0].idFromFingerprint(1), 0u);
  EXPECT_EQ((*array)[0].idFromFingerprint(99),
            IndexedFloatFeature::kInvalidIndex);

  EXPECT_EQ((*array)[1].lookup_cache_size(), 8u);
  EXPECT_EQ((*array)[1].idFromFingerprint(0), 0u);
  EXPECT_EQ((*array)[1].idFromFingerprint(10), 1u);
  EXPECT_EQ((*array)[1].idFromFingerprint(20), 2u);
  EXPECT_EQ((*array)[1].idFromFingerprint(99),
            IndexedFloatFeature::kInvalidIndex);

  EXPECT_EQ((*array)[2].lookup_cache_size(), 2u);
  EXPECT_EQ((*array)[2].idFromFingerprint(777), 1u);
  EXPECT_EQ((*array)[2].idFromFingerprint(0),
            IndexedFloatFeature::kInvalidIndex);
  EXPECT_EQ((*array)[2].idFromFingerprint(10), 0u);
}

TEST(FeatureIndexerTest, RejectsInvalidEnumsNullVectorsAndMalformedKeys) {
  // Unknown hash_fn enum value.
  {
    flatbuffers::FlatBufferBuilder fbb;
    const auto fb_keys = BuildFeatureKeysData(
        std::vector<IndexedFloatFeature::IndexType>{1, 2}, fbb);
    const auto fb_weights =
        CreateFeatureWeightsFloats(
            fbb, fbb.CreateVector(std::vector<float>{1.0f, 2.0f}))
            .Union();
    fbb.Finish(CreateFeatureIndexerData(
        fbb, fb_keys, FeatureWeightsData::FeatureWeightsFloats, fb_weights,
        static_cast<FeatureIndexerHashFunction>(99)));
    const auto fi = FeatureIndexer::New(
        flatbuffers::GetRoot<FeatureIndexerData>(fbb.GetBufferPointer()));
    EXPECT_NOT_OK(fi->status());
    EXPECT_NOT_OK(fi->Validate());
    EXPECT_EQ(fi->size(), 0u);
  }

  // Unknown weights_type union value.
  {
    flatbuffers::FlatBufferBuilder fbb;
    const auto fb_keys = BuildFeatureKeysData(
        std::vector<IndexedFloatFeature::IndexType>{1, 2}, fbb);
    fbb.Finish(CreateFeatureIndexerData(
        fbb, fb_keys, static_cast<FeatureWeightsData>(99),
        flatbuffers::Offset<void>(), FeatureIndexerHashFunction::XXHASH32));
    const auto* data =
        flatbuffers::GetRoot<FeatureIndexerData>(fbb.GetBufferPointer());
    EXPECT_EQ(FeatureIndexer::GetNumWeights(*data), 0u);
    const auto fi = FeatureIndexer::New(data);
    EXPECT_NOT_OK(fi->status());
  }

  // Non-NONE weights_type with null union table pointer.
  for (const auto weights_type :
       {FeatureWeightsData::FeatureWeightsFloats,
        FeatureWeightsData::FeatureWeightsQuantizedFixed8,
        FeatureWeightsData::FeatureWeightsQuantizedFixed16}) {
    flatbuffers::FlatBufferBuilder fbb;
    const auto fb_keys = BuildFeatureKeysData(
        std::vector<IndexedFloatFeature::IndexType>{1, 2}, fbb);
    fbb.Finish(CreateFeatureIndexerData(fbb, fb_keys, weights_type,
                                        flatbuffers::Offset<void>(),
                                        FeatureIndexerHashFunction::XXHASH32));
    const auto* data =
        flatbuffers::GetRoot<FeatureIndexerData>(fbb.GetBufferPointer());
    EXPECT_EQ(FeatureIndexer::GetNumWeights(*data), 0u);
    const auto fi = FeatureIndexer::New(data);
    EXPECT_NOT_OK(fi->status());
    EXPECT_EQ(fi->size(), 0u);
  }

  // Null weights vector in FeatureWeightsFloats.
  {
    flatbuffers::FlatBufferBuilder fbb;
    const auto fb_keys = BuildFeatureKeysData(
        std::vector<IndexedFloatFeature::IndexType>{1, 2}, fbb);
    const auto fb_weights = CreateFeatureWeightsFloats(fbb, 0).Union();
    fbb.Finish(CreateFeatureIndexerData(
        fbb, fb_keys, FeatureWeightsData::FeatureWeightsFloats, fb_weights,
        FeatureIndexerHashFunction::XXHASH32));
    const auto* data =
        flatbuffers::GetRoot<FeatureIndexerData>(fbb.GetBufferPointer());
    EXPECT_EQ(FeatureIndexer::GetNumWeights(*data), 0u);
    const auto fi = FeatureIndexer::New(data);
    EXPECT_EQ(fi->status().code(), absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(fi->size(), 0u);
  }

  // Null codebook or weight_indices in QuantizedFixed8 / QuantizedFixed16.
  {
    flatbuffers::FlatBufferBuilder fbb;
    const auto fb_keys = BuildFeatureKeysData(
        std::vector<IndexedFloatFeature::IndexType>{1, 2}, fbb);
    const auto fb_weights =
        CreateFeatureWeightsQuantizedFixed8(
            fbb, /*codebook=*/0,
            fbb.CreateVector(std::vector<std::uint8_t>{0, 1}))
            .Union();
    fbb.Finish(CreateFeatureIndexerData(
        fbb, fb_keys, FeatureWeightsData::FeatureWeightsQuantizedFixed8,
        fb_weights, FeatureIndexerHashFunction::XXHASH32));
    EXPECT_NOT_OK(FeatureIndexer::New(flatbuffers::GetRoot<FeatureIndexerData>(
                                          fbb.GetBufferPointer()))
                      ->status());
  }
  {
    flatbuffers::FlatBufferBuilder fbb;
    const auto fb_keys = BuildFeatureKeysData(
        std::vector<IndexedFloatFeature::IndexType>{1, 2}, fbb);
    const auto fb_weights =
        CreateFeatureWeightsQuantizedFixed8(
            fbb, fbb.CreateVector(std::vector<float>(256, 0.0f)),
            /*weight_indices=*/0)
            .Union();
    fbb.Finish(CreateFeatureIndexerData(
        fbb, fb_keys, FeatureWeightsData::FeatureWeightsQuantizedFixed8,
        fb_weights, FeatureIndexerHashFunction::XXHASH32));
    const auto* data =
        flatbuffers::GetRoot<FeatureIndexerData>(fbb.GetBufferPointer());
    EXPECT_EQ(FeatureIndexer::GetNumWeights(*data), 0u);
    EXPECT_NOT_OK(FeatureIndexer::New(data)->status());
  }
  {
    flatbuffers::FlatBufferBuilder fbb;
    const auto fb_keys = BuildFeatureKeysData(
        std::vector<IndexedFloatFeature::IndexType>{1, 2}, fbb);
    const auto fb_weights =
        CreateFeatureWeightsQuantizedFixed16(
            fbb, /*codebook=*/0,
            fbb.CreateVector(std::vector<std::uint16_t>{0, 1}))
            .Union();
    fbb.Finish(CreateFeatureIndexerData(
        fbb, fb_keys, FeatureWeightsData::FeatureWeightsQuantizedFixed16,
        fb_weights, FeatureIndexerHashFunction::XXHASH32));
    EXPECT_NOT_OK(FeatureIndexer::New(flatbuffers::GetRoot<FeatureIndexerData>(
                                          fbb.GetBufferPointer()))
                      ->status());
  }

  // Unsupported Elias-Fano version in keys rejected in O(1) by Load().
  {
    flatbuffers::FlatBufferBuilder fbb;
    std::vector<std::uint8_t> v1_keys(64, 0);
    v1_keys[0] = 1;
    const auto fb_keys = fbb.CreateVector(v1_keys);
    const auto fb_weights =
        CreateFeatureWeightsFloats(fbb, fbb.CreateVector(std::vector<float>{}))
            .Union();
    fbb.Finish(CreateFeatureIndexerData(
        fbb, fb_keys, FeatureWeightsData::FeatureWeightsFloats, fb_weights,
        FeatureIndexerHashFunction::XXHASH32));
    EXPECT_NOT_OK(FeatureIndexer::New(flatbuffers::GetRoot<FeatureIndexerData>(
                                          fbb.GetBufferPointer()))
                      ->status());
  }
}

TEST(FeatureIndexerTest, ValidateChecksEliasFanoKeysPayload) {
  std::vector<std::uint32_t> keys;
  std::vector<float> weights;
  for (std::uint32_t i = 0; i < 400; ++i) {
    keys.push_back(i * 17 + 1);
    weights.push_back(static_cast<float>(i));
  }

  flatbuffers::FlatBufferBuilder fbb;
  const auto fb_keys = BuildFeatureKeysData(keys, fbb);
  const auto fb_weights =
      CreateFeatureWeightsFloats(fbb, fbb.CreateVector(weights)).Union();
  fbb.Finish(CreateFeatureIndexerData(
      fbb, fb_keys, FeatureWeightsData::FeatureWeightsFloats, fb_weights,
      FeatureIndexerHashFunction::XXHASH32));

  const auto* valid_data =
      flatbuffers::GetRoot<FeatureIndexerData>(fbb.GetBufferPointer());
  const auto valid_fi = FeatureIndexer::New(valid_data);
  ABSL_ASSERT_OK(valid_fi->status());
  ABSL_EXPECT_OK(valid_fi->Validate());

  // Corrupt bitvector/index bytes inside keys while preserving header & length.
  std::vector<std::uint8_t> corrupted_keys(valid_data->keys()->begin(),
                                           valid_data->keys()->end());
  ASSERT_GT(corrupted_keys.size(), 16u);
  for (std::size_t i = 10; i < corrupted_keys.size(); ++i) {
    corrupted_keys[i] = 0;
  }
  flatbuffers::FlatBufferBuilder corrupted_fbb;
  const auto corrupted_fb_keys = corrupted_fbb.CreateVector(corrupted_keys);
  const auto corrupted_fb_weights =
      CreateFeatureWeightsFloats(corrupted_fbb,
                                 corrupted_fbb.CreateVector(weights))
          .Union();
  corrupted_fbb.Finish(CreateFeatureIndexerData(
      corrupted_fbb, corrupted_fb_keys,
      FeatureWeightsData::FeatureWeightsFloats, corrupted_fb_weights,
      FeatureIndexerHashFunction::XXHASH32));
  const auto corrupted_fi =
      FeatureIndexer::New(flatbuffers::GetRoot<FeatureIndexerData>(
          corrupted_fbb.GetBufferPointer()));
  ABSL_EXPECT_OK(corrupted_fi->status());
  EXPECT_NOT_OK(corrupted_fi->Validate());
}

TEST(FeatureIndexerTest, QuantizedPartialAndEmptyCodebookValidation) {
  // Empty quantized Fixed8 and Fixed16 indexers (0 keys, 0 codebook) are valid.
  {
    flatbuffers::FlatBufferBuilder fbb;
    const auto fb_keys = BuildFeatureKeysData(
        std::vector<IndexedFloatFeature::IndexType>{}, fbb);
    const auto fb_weights = CreateFeatureWeightsQuantizedFixed8(
                                fbb, fbb.CreateVector(std::vector<float>{}),
                                fbb.CreateVector(std::vector<std::uint8_t>{}))
                                .Union();
    fbb.Finish(CreateFeatureIndexerData(
        fbb, fb_keys, FeatureWeightsData::FeatureWeightsQuantizedFixed8,
        fb_weights, FeatureIndexerHashFunction::XXHASH32));
    const auto fi = FeatureIndexer::New(
        flatbuffers::GetRoot<FeatureIndexerData>(fbb.GetBufferPointer()));
    ABSL_EXPECT_OK(fi->status());
    ABSL_EXPECT_OK(fi->Validate());
    EXPECT_EQ(fi->size(), 0u);
  }
  {
    flatbuffers::FlatBufferBuilder fbb;
    const auto fb_keys = BuildFeatureKeysData(
        std::vector<IndexedFloatFeature::IndexType>{}, fbb);
    const auto fb_weights = CreateFeatureWeightsQuantizedFixed16(
                                fbb, fbb.CreateVector(std::vector<float>{}),
                                fbb.CreateVector(std::vector<std::uint16_t>{}))
                                .Union();
    fbb.Finish(CreateFeatureIndexerData(
        fbb, fb_keys, FeatureWeightsData::FeatureWeightsQuantizedFixed16,
        fb_weights, FeatureIndexerHashFunction::XXHASH32));
    const auto fi = FeatureIndexer::New(
        flatbuffers::GetRoot<FeatureIndexerData>(fbb.GetBufferPointer()));
    ABSL_EXPECT_OK(fi->status());
    ABSL_EXPECT_OK(fi->Validate());
    EXPECT_EQ(fi->size(), 0u);
  }

  // Partial codebook (< 1 << 8 / < 1 << 16) with valid indices loads and
  // validates.
  {
    flatbuffers::FlatBufferBuilder fbb;
    const auto fb_keys = BuildFeatureKeysData(
        std::vector<IndexedFloatFeature::IndexType>{10, 20}, fbb);
    const auto fb_weights =
        CreateFeatureWeightsQuantizedFixed8(
            fbb, fbb.CreateVector(std::vector<float>{-1.5f, 2.5f}),
            fbb.CreateVector(std::vector<std::uint8_t>{0, 1}))
            .Union();
    fbb.Finish(CreateFeatureIndexerData(
        fbb, fb_keys, FeatureWeightsData::FeatureWeightsQuantizedFixed8,
        fb_weights, FeatureIndexerHashFunction::XXHASH32));
    const auto fi = FeatureIndexer::New(
        flatbuffers::GetRoot<FeatureIndexerData>(fbb.GetBufferPointer()));
    ABSL_ASSERT_OK(fi->status());
    ABSL_EXPECT_OK(fi->Validate());
    EXPECT_FLOAT_EQ(fi->GetWeight(0), -1.5f);
    EXPECT_FLOAT_EQ(fi->GetWeight(1), 2.5f);
  }
  {
    flatbuffers::FlatBufferBuilder fbb;
    const auto fb_keys = BuildFeatureKeysData(
        std::vector<IndexedFloatFeature::IndexType>{10, 20}, fbb);
    const auto fb_weights =
        CreateFeatureWeightsQuantizedFixed16(
            fbb, fbb.CreateVector(std::vector<float>{-1.5f, 2.5f}),
            fbb.CreateVector(std::vector<std::uint16_t>{1, 0}))
            .Union();
    fbb.Finish(CreateFeatureIndexerData(
        fbb, fb_keys, FeatureWeightsData::FeatureWeightsQuantizedFixed16,
        fb_weights, FeatureIndexerHashFunction::XXHASH32));
    const auto fi = FeatureIndexer::New(
        flatbuffers::GetRoot<FeatureIndexerData>(fbb.GetBufferPointer()));
    ABSL_ASSERT_OK(fi->status());
    ABSL_EXPECT_OK(fi->Validate());
    EXPECT_FLOAT_EQ(fi->GetWeight(0), 2.5f);
    EXPECT_FLOAT_EQ(fi->GetWeight(1), -1.5f);
  }

  // Empty codebook with non-empty weights is rejected in Load().
  {
    flatbuffers::FlatBufferBuilder fbb;
    const auto fb_keys = BuildFeatureKeysData(
        std::vector<IndexedFloatFeature::IndexType>{10}, fbb);
    const auto fb_weights = CreateFeatureWeightsQuantizedFixed8(
                                fbb, fbb.CreateVector(std::vector<float>{}),
                                fbb.CreateVector(std::vector<std::uint8_t>{0}))
                                .Union();
    fbb.Finish(CreateFeatureIndexerData(
        fbb, fb_keys, FeatureWeightsData::FeatureWeightsQuantizedFixed8,
        fb_weights, FeatureIndexerHashFunction::XXHASH32));
    EXPECT_NOT_OK(FeatureIndexer::New(flatbuffers::GetRoot<FeatureIndexerData>(
                                          fbb.GetBufferPointer()))
                      ->status());
  }

  // Oversized codebook (> 1 << 8) is rejected in Load().
  {
    flatbuffers::FlatBufferBuilder fbb;
    const auto fb_keys = BuildFeatureKeysData(
        std::vector<IndexedFloatFeature::IndexType>{10}, fbb);
    const auto fb_weights =
        CreateFeatureWeightsQuantizedFixed8(
            fbb, fbb.CreateVector(std::vector<float>(257, 0.0f)),
            fbb.CreateVector(std::vector<std::uint8_t>{0}))
            .Union();
    fbb.Finish(CreateFeatureIndexerData(
        fbb, fb_keys, FeatureWeightsData::FeatureWeightsQuantizedFixed8,
        fb_weights, FeatureIndexerHashFunction::XXHASH32));
    EXPECT_NOT_OK(FeatureIndexer::New(flatbuffers::GetRoot<FeatureIndexerData>(
                                          fbb.GetBufferPointer()))
                      ->status());
  }

  // Partial codebook with out-of-range weight index is rejected by Validate().
  {
    flatbuffers::FlatBufferBuilder fbb;
    const auto fb_keys = BuildFeatureKeysData(
        std::vector<IndexedFloatFeature::IndexType>{10, 20}, fbb);
    const auto fb_weights =
        CreateFeatureWeightsQuantizedFixed8(
            fbb, fbb.CreateVector(std::vector<float>{-1.5f, 2.5f}),
            fbb.CreateVector(std::vector<std::uint8_t>{0, 2}))
            .Union();
    fbb.Finish(CreateFeatureIndexerData(
        fbb, fb_keys, FeatureWeightsData::FeatureWeightsQuantizedFixed8,
        fb_weights, FeatureIndexerHashFunction::XXHASH32));
    const auto fi = FeatureIndexer::New(
        flatbuffers::GetRoot<FeatureIndexerData>(fbb.GetBufferPointer()));
    ABSL_ASSERT_OK(fi->status());
    EXPECT_EQ(fi->Validate().code(), absl::StatusCode::kInvalidArgument);
  }
  {
    flatbuffers::FlatBufferBuilder fbb;
    const auto fb_keys = BuildFeatureKeysData(
        std::vector<IndexedFloatFeature::IndexType>{10, 20}, fbb);
    const auto fb_weights =
        CreateFeatureWeightsQuantizedFixed16(
            fbb, fbb.CreateVector(std::vector<float>{-1.5f, 2.5f}),
            fbb.CreateVector(std::vector<std::uint16_t>{0, 2}))
            .Union();
    fbb.Finish(CreateFeatureIndexerData(
        fbb, fb_keys, FeatureWeightsData::FeatureWeightsQuantizedFixed16,
        fb_weights, FeatureIndexerHashFunction::XXHASH32));
    const auto fi = FeatureIndexer::New(
        flatbuffers::GetRoot<FeatureIndexerData>(fbb.GetBufferPointer()));
    ABSL_ASSERT_OK(fi->status());
    EXPECT_EQ(fi->Validate().code(), absl::StatusCode::kInvalidArgument);
  }
}

TEST(FeatureIndexerTest, RequiresZerosIndexAboveMaxBitsNoIndex) {
  auto encode_keys = [](elias_fano::Options::Index index, int count) {
    elias_fano::Encoder2 encoder(index);
    for (int i = 0; i < count; ++i) {
      EXPECT_TRUE(encoder.Append(static_cast<std::uint64_t>(i) * 7));
    }
    return encoder.FinalizeToStr();
  };

  // Small key sets (bits() <= kMaxBitsNoIndex) are accepted without ZEROS.
  {
    ABSL_ASSERT_OK_AND_ASSIGN(const std::string small_keys,
                              encode_keys(elias_fano::Options::NONE, 2));
    ABSL_ASSERT_OK_AND_ASSIGN(
        const elias_fano::Options opts,
        elias_fano::Options::Decode(absl::MakeSpan(small_keys)));
    ASSERT_LE(opts.bits(), elias_fano::Options::kMaxBitsNoIndex);
    flatbuffers::FlatBufferBuilder fbb;
    const auto fb_keys = fbb.CreateVector(
        reinterpret_cast<const std::uint8_t*>(small_keys.data()),
        small_keys.size());
    const auto fb_weights =
        CreateFeatureWeightsFloats(
            fbb, fbb.CreateVector(std::vector<float>{1.0f, 2.0f}))
            .Union();
    fbb.Finish(CreateFeatureIndexerData(
        fbb, fb_keys, FeatureWeightsData::FeatureWeightsFloats, fb_weights,
        FeatureIndexerHashFunction::XXHASH32));
    const auto fi = FeatureIndexer::New(
        flatbuffers::GetRoot<FeatureIndexerData>(fbb.GetBufferPointer()));
    ABSL_EXPECT_OK(fi->status());
    ABSL_EXPECT_OK(fi->Validate());
  }

  // Larger key sets (bits() > kMaxBitsNoIndex) missing ZEROS are rejected in
  // Load().
  for (const elias_fano::Options::Index index :
       {elias_fano::Options::NONE, elias_fano::Options::ONES}) {
    ABSL_ASSERT_OK_AND_ASSIGN(const std::string keys, encode_keys(index, 100));
    ABSL_ASSERT_OK_AND_ASSIGN(
        const elias_fano::Options opts,
        elias_fano::Options::Decode(absl::MakeSpan(keys)));
    ASSERT_GT(opts.bits(), elias_fano::Options::kMaxBitsNoIndex);
    flatbuffers::FlatBufferBuilder fbb;
    const auto fb_keys = fbb.CreateVector(
        reinterpret_cast<const std::uint8_t*>(keys.data()), keys.size());
    const auto fb_weights = CreateFeatureWeightsFloats(
                                fbb, fbb.CreateVector(std::vector<float>(100)))
                                .Union();
    fbb.Finish(CreateFeatureIndexerData(
        fbb, fb_keys, FeatureWeightsData::FeatureWeightsFloats, fb_weights,
        FeatureIndexerHashFunction::XXHASH32));
    const auto fi = FeatureIndexer::New(
        flatbuffers::GetRoot<FeatureIndexerData>(fbb.GetBufferPointer()));
    EXPECT_EQ(fi->status().code(), absl::StatusCode::kInvalidArgument);
    EXPECT_EQ(fi->Validate().code(), absl::StatusCode::kInvalidArgument);
  }
}

TEST(FeatureIndexerTest, ValidateRejectsNonFiniteWeights) {
  for (const float bad_value : {std::numeric_limits<float>::quiet_NaN(),
                                std::numeric_limits<float>::signaling_NaN(),
                                std::numeric_limits<float>::infinity(),
                                -std::numeric_limits<float>::infinity()}) {
    {
      flatbuffers::FlatBufferBuilder fbb;
      const auto fb_keys = BuildFeatureKeysData(
          std::vector<IndexedFloatFeature::IndexType>{10, 20}, fbb);
      const auto fb_weights =
          CreateFeatureWeightsFloats(
              fbb, fbb.CreateVector(std::vector<float>{1.0f, bad_value}))
              .Union();
      fbb.Finish(CreateFeatureIndexerData(
          fbb, fb_keys, FeatureWeightsData::FeatureWeightsFloats, fb_weights,
          FeatureIndexerHashFunction::XXHASH32));
      const auto fi = FeatureIndexer::New(
          flatbuffers::GetRoot<FeatureIndexerData>(fbb.GetBufferPointer()));
      ABSL_EXPECT_OK(fi->status());
      EXPECT_EQ(fi->Validate().code(), absl::StatusCode::kInvalidArgument);
    }
    {
      flatbuffers::FlatBufferBuilder fbb;
      const auto fb_keys = BuildFeatureKeysData(
          std::vector<IndexedFloatFeature::IndexType>{10, 20}, fbb);
      const auto fb_weights =
          CreateFeatureWeightsQuantizedFixed8(
              fbb, fbb.CreateVector(std::vector<float>{1.0f, bad_value}),
              fbb.CreateVector(std::vector<std::uint8_t>{0, 0}))
              .Union();
      fbb.Finish(CreateFeatureIndexerData(
          fbb, fb_keys, FeatureWeightsData::FeatureWeightsQuantizedFixed8,
          fb_weights, FeatureIndexerHashFunction::XXHASH32));
      const auto fi = FeatureIndexer::New(
          flatbuffers::GetRoot<FeatureIndexerData>(fbb.GetBufferPointer()));
      ABSL_EXPECT_OK(fi->status());
      EXPECT_EQ(fi->Validate().code(), absl::StatusCode::kInvalidArgument);
    }
    {
      flatbuffers::FlatBufferBuilder fbb;
      const auto fb_keys = BuildFeatureKeysData(
          std::vector<IndexedFloatFeature::IndexType>{10, 20}, fbb);
      const auto fb_weights =
          CreateFeatureWeightsQuantizedFixed16(
              fbb, fbb.CreateVector(std::vector<float>{1.0f, bad_value}),
              fbb.CreateVector(std::vector<std::uint16_t>{0, 1}))
              .Union();
      fbb.Finish(CreateFeatureIndexerData(
          fbb, fb_keys, FeatureWeightsData::FeatureWeightsQuantizedFixed16,
          fb_weights, FeatureIndexerHashFunction::XXHASH32));
      const auto fi = FeatureIndexer::New(
          flatbuffers::GetRoot<FeatureIndexerData>(fbb.GetBufferPointer()));
      ABSL_EXPECT_OK(fi->status());
      EXPECT_EQ(fi->Validate().code(), absl::StatusCode::kInvalidArgument);
    }
  }
}

}  // namespace subako_nlp
